import getpass
import hashlib
import hmac
import io
import json
import math
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import timedelta
from pathlib import Path

from flask import Flask, abort, g, jsonify, request, send_file, session
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

from catalog import (CODES, DECISIONS, HEADERS, ROOT, RUBRICS, STATUSES, TITLES, Conflict, connect,
                     initialize, normalize, save_review, write_transaction)

def create_app(path, team_host=None):
    path = Path(path)
    initialize(path)
    app = Flask(__name__, static_folder=str(ROOT/"static"), static_url_path="/static")
    app.json.ensure_ascii = False
    with closing(connect(path)) as db:
        secret = db.execute("SELECT value FROM meta WHERE key='session_key'").fetchone()[0]
        if not team_host:
            local_login = "@local:" + getpass.getuser()
            db.execute("INSERT OR IGNORE INTO users(login,name) VALUES(?,?)", (local_login, getpass.getuser()))
            local_id = db.execute("SELECT id FROM users WHERE login=?", (local_login,)).fetchone()[0]
    app.config.update(SECRET_KEY=secret, MAX_CONTENT_LENGTH=16384, SESSION_COOKIE_NAME="kadro_session",
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                      SESSION_COOKIE_SECURE=bool(team_host), PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
                      TRUSTED_HOSTS=[team_host] if team_host else ["localhost","127.0.0.1"])
    dummy_hash = generate_password_hash(secrets.token_urlsafe(24)) if team_host else None

    def db():
        if "connection" not in g:
            g.connection = connect(path)
        return g.connection

    @app.teardown_appcontext
    def close(_):
        if "connection" in g:
            g.connection.close()

    @app.before_request
    def authorize():
        if not team_host and request.remote_addr not in ("127.0.0.1","::1"):
            abort(403)
        if not request.path.startswith("/api/"):
            return
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403, "Откройте приложение напрямую.")
        if request.method != "GET" and request.method != "HEAD":
            origin = request.headers.get("Origin")
            if origin and origin != ("https://" if team_host else "http://") + request.host:
                abort(403, "Недопустимый источник запроса.")
            token = session.get("csrf")
            supplied = request.headers.get("X-CSRF-Token","")
            if not token or not supplied.isascii() or not hmac.compare_digest(token,supplied):
                abort(403, "Обновите страницу и повторите действие.")
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        if not team_host:
            g.user = db().execute("SELECT * FROM users WHERE id=?", (local_id,)).fetchone()
        else:
            g.user = db().execute("SELECT * FROM users WHERE id=? AND generation=? AND password IS NOT NULL",
                                  (session.get("uid"),session.get("generation"))).fetchone()
        if not g.user and request.path not in ("/api/session","/api/login"):
            abort(401,"Войдите в рабочее пространство.")

    @app.after_request
    def headers(resp):
        resp.headers.update({
            "X-Content-Type-Options":"nosniff", "X-Frame-Options":"DENY","Referrer-Policy":"same-origin",
            "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'",
            "Cache-Control":"no-store" if request.path.startswith("/api/") else "no-cache",
        })
        return resp

    @app.errorhandler(HTTPException)
    def http_error(err):
        return jsonify(error=err.description),err.code

    @app.errorhandler(sqlite3.OperationalError)
    def operational_error(error):
        if "locked" in str(error).lower():
            return jsonify(error="База занята. Повторите действие."),503
        app.logger.exception("Database operation failed")
        return jsonify(error="Не удалось выполнить запрос к базе данных."),500

    def payload():
        data = request.get_json(silent=True)
        if not isinstance(data,dict):
            abort(400,"Ожидается объект JSON.")
        return data

    def session_response():
        user = {"name":g.user["name"],"login":g.user["login"]} if g.user else None
        return jsonify(user=user, csrf=session["csrf"], team=bool(team_host), rubrics=RUBRICS)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/healthz")
    def health():
        db().execute("SELECT 1 FROM records LIMIT 1").fetchone()
        return jsonify(status="ok",service="kadroteka")

    @app.get("/api/session")
    def session_details():
        return session_response()

    @app.post("/api/login")
    def login():
        if not team_host:
            abort(400)
        data = payload()
        name, password = data.get("login"),data.get("password")
        if not isinstance(name,str) or not isinstance(password,str) or len(name)>128 or len(password)>256:
            abort(400,"Проверьте имя и пароль.")
        name = normalize(name)
        now = int(time.time())
        keys = [hashlib.sha256(v.encode()).hexdigest() for v in ("login:"+name, "ip:"+str(request.remote_addr))]
        with write_transaction(db()):
            db().execute("DELETE FROM login_attempts WHERE since<?",(now-900,))
            for k,limit in zip(keys,(10,80)):
                hit = db().execute("SELECT attempts FROM login_attempts WHERE key=?",(k,)).fetchone()
                if hit and hit[0] >= limit:
                    abort(429,"Много попыток входа. Повторите через 15 минут.")
            for k in keys:
                db().execute("""INSERT INTO login_attempts VALUES(?,?,1)
                                ON CONFLICT(key) DO UPDATE SET attempts=attempts+1""",(k,now))
        account = db().execute("SELECT * FROM users WHERE login=? AND password IS NOT NULL",(name,)).fetchone()
        valid = check_password_hash(account["password"] if account else dummy_hash,password)
        if not account or not valid:
            abort(401,"Неверное имя пользователя или пароль.")
        db().execute("DELETE FROM login_attempts WHERE key=?",(keys[0],))
        session.clear()
        session.permanent = True
        session.update(uid=account["id"],generation=account["generation"],csrf=secrets.token_urlsafe(32))
        g.user = account
        return session_response()

    @app.post("/api/logout")
    def logout():
        session.clear()
        return jsonify(ok=True)

    @app.get("/api/stats")
    def stats():
        db().execute("BEGIN")
        row = db().execute("""SELECT count(*) total, count(*) FILTER(WHERE state='pending') pending,
                  count(*) FILTER(WHERE flagged=1 AND state='pending') priority,
                  count(*) FILTER(WHERE state!='pending') reviewed FROM records""").fetchone()
        by_rubric = db().execute("""SELECT first AS code,count(*) total,count(*) FILTER(WHERE state!='pending') reviewed
                                     FROM records GROUP BY first""").fetchall()
        saved = db().execute("SELECT count(*) FROM bookmarks WHERE actor=?",(g.user["id"],)).fetchone()[0]
        return jsonify(**dict(row),saved=saved,classes=[dict(x) for x in by_rubric])

    def page_number():
        value = request.args.get("page","1")
        if not value.isascii() or not value.isdigit() or len(value)>7 or int(value)<1:
            abort(400,"Неверный номер страницы.")
        return int(value)

    def conditions():
        parts,params = [],[]
        scope = request.args.get("scope","pending")
        if scope in STATUSES:
            parts.append("r.state=?"); params.append(scope)
        elif scope=="reviewed":
            parts.append("r.state!='pending'")
        elif scope=="saved":
            parts.append("b.record IS NOT NULL")
        elif scope!="all":
            abort(400,"Неизвестный статус.")
        if request.args.get("priority")=="1":
            parts.append("r.flagged=1")
        rubric = request.args.get("rubric","")
        if rubric:
            if rubric not in TITLES:
                abort(400,"Неизвестная рубрика.")
            parts.append("r.first=?"); params.append(rubric)
        search = normalize(request.args.get("q",""))
        if len(search)>180:
            abort(400,"Слишком длинная строка поиска.")
        for word in search.split():
            parts.append("instr(r.search,?)>0");params.append(word)
        return (" WHERE "+" AND ".join(parts) if parts else ""),params

    @app.get("/api/records")
    def records():
        page = page_number()
        where,params = conditions()
        source = " FROM records r LEFT JOIN bookmarks b ON b.record=r.id AND b.actor=?"+where
        params.insert(0,g.user["id"])
        db().execute("BEGIN")
        total = db().execute("SELECT count(*)"+source,params).fetchone()[0]
        size = 12
        focus = request.args.get("focus",type=int)
        if focus is not None:
            clause = " AND " if where else " WHERE "
            if db().execute("SELECT 1"+source+clause+"r.id=?",[*params,focus]).fetchone():
                before = db().execute("SELECT count(*)"+source+clause+"r.id<?",[*params,focus]).fetchone()[0]
                page = 1 + before//size
        page = min(page,max(1,math.ceil(total/size)))
        rows = db().execute("SELECT r.id,r.catalog_id,r.title,r.author,r.year,r.first,r.p1,r.flagged,r.state,b.record IS NOT NULL AS saved"
                            +source+" ORDER BY r.id LIMIT ? OFFSET ?",[*params,size,(page-1)*size]).fetchall()
        return jsonify(items=[dict(x) for x in rows],total=total,page=page,size=size)

    def record(rid):
        row = db().execute("""SELECT r.*,u.name reviewer_name, EXISTS(SELECT 1 FROM bookmarks b
                            WHERE b.record=r.id AND b.actor=?) saved FROM records r LEFT JOIN users u ON u.id=r.reviewer
                            WHERE r.id=?""", (g.user["id"],rid)).fetchone()
        if not row:
            abort(404,"Запись не найдена.")
        data = dict(row)
        for key in ("above","copies","labels"):
            data[key] = json.loads(data[key])
        del data["search"]
        return data

    @app.get("/api/records/<int:rid>")
    def detail(rid):
        return jsonify(record(rid))

    @app.put("/api/records/<int:rid>/bookmark")
    def bookmark(rid):
        saved = payload().get("saved")
        if not isinstance(saved,bool):
            abort(400)
        with write_transaction(db()):
            record(rid)
            if saved:
                db().execute("INSERT OR IGNORE INTO bookmarks VALUES(?,?)",(g.user["id"],rid))
            else:
                db().execute("DELETE FROM bookmarks WHERE actor=? AND record=?",(g.user["id"],rid))
        return jsonify(saved=saved)

    @app.post("/api/records/<int:rid>/review")
    def review(rid):
        data = payload()
        state, revision, note = data.get("state"),data.get("revision"),data.get("note","")
        labels = data.get("labels",[])
        if not isinstance(state,str) or state not in STATUSES or type(revision) is not int or revision<0:
            abort(400,"Проверьте решение и версию записи.")
        if not isinstance(note,str) or len(note)>2000 or any(ord(c)<32 and c not in "\n\t\r" for c in note):
            abort(400,"Комментарий должен содержать до 2 000 печатных символов.")
        if not isinstance(labels,list) or any(not isinstance(k,str) or k not in TITLES for k in labels):
            abort(400,"Выберите рубрики из справочника.")
        labels = list(dict.fromkeys(labels))
        try:
            with write_transaction(db()):
                r = record(rid)
                if r["revision"] != revision:
                    raise Conflict()
                if state=="accepted":
                    labels = [r["first"]]
                elif state=="corrected":
                    if not labels or labels==[r["first"]]:
                        abort(400,"Для исправления выберите другой набор рубрик.")
                else:
                    labels = []
                note = note.strip()
                if (state,labels,note)!=(r["state"],r["labels"],r["note"]):
                    save_review(db(),rid,revision,state,labels,note,g.user["id"])
                result = record(rid)
        except Conflict:
            return jsonify(error="Запись уже изменена. Сверьте актуальное решение и повторите действие.",record=record(rid)),409
        return jsonify(result)

    @app.get("/api/history")
    def history():
        page = page_number()
        rid = request.args.get("record",type=int)
        where,params = (" WHERE e.record=?",[rid]) if rid is not None else ("",[])
        db().execute("BEGIN")
        total = db().execute("SELECT count(*) FROM events e"+where,params).fetchone()[0]
        page = min(page,max(1,math.ceil(total/25)))
        rows = db().execute("""SELECT e.*,r.title,r.catalog_id,u.name actor_name FROM events e
                    JOIN records r ON r.id=e.record JOIN users u ON u.id=e.actor"""+where+
                    " ORDER BY e.id DESC LIMIT 25 OFFSET ?",[*params,(page-1)*25]).fetchall()
        return jsonify(items=[dict(dict(x),labels=json.loads(x["labels"])) for x in rows],total=total,page=page,size=25)

    @app.get("/api/export")
    def export():
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        from openpyxl.cell import WriteOnlyCell
        reviewed_only = request.args.get("scope","all")=="reviewed"
        db().execute("BEGIN")
        wb = Workbook(write_only=True)
        ws = wb.create_sheet("Предложения")
        def write(sheet,values,header=False):
            cells = []
            for value in values:
                cell = WriteOnlyCell(sheet,value=value)
                if isinstance(value,str):
                    cell.data_type = "s"
                if header:
                    cell.font = Font(bold=True,color="FFFFFF")
                    cell.fill = PatternFill("solid",fgColor="255044")
                    cell.alignment = Alignment(wrap_text=True)
                cells.append(cell)
            sheet.append(cells)
        names = HEADERS + ["Решение библиографа","Раздел по решению библиографа","Комментарий","Библиограф","Дата (UTC)","Версия"]
        ws.freeze_panes = "C2"
        for i,width in enumerate([26,48,24,10,38,16,38,16,45,20,14,40,38,22,45,48,22,28,10],1):
            ws.column_dimensions[get_column_letter(i)].width = width
        write(ws,names,True)
        joined = lambda value:"; ".join(TITLES[k] for k in json.loads(value))
        sql = "SELECT r.*,u.name actor_name FROM records r LEFT JOIN users u ON u.id=r.reviewer"
        n = 0
        for v in db().execute(sql+(" WHERE state!='pending'" if reviewed_only else "")+" ORDER BY r.id"):
            write(ws,[v["catalog_id"],v["title"],v["author"],v["year"],TITLES[v["first"]],v["p1"],TITLES[v["second"]],v["p2"],
                      joined(v["above"]),v["spread"],"да" if v["flagged"] else "нет",v["features"],joined(v["copies"]),
                      DECISIONS.get(v["state"],""),joined(v["labels"]),v["note"],v["actor_name"],v["reviewed_at"],v["revision"]])
            n+=1
        ws.auto_filter.ref=f"A1:S{n+1}"
        buf=io.BytesIO()
        wb.save(buf)
        buf.seek(0)
        return send_file(buf,as_attachment=True,download_name="Кадротека — решения.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    return app
