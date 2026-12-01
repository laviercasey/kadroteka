import csv
import hashlib
import io
import json
import math
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parent / "rubricator/results/suggestions.csv"
DEFAULT_BOOK = ROOT.parent / "rubricator/results/rubricator_suggestions.xlsx"
RUBRICS = json.loads((ROOT / "rubrics.json").read_text(encoding="utf-8"))
TITLES = {r["code"]: r["title"] for r in RUBRICS}
CODES = {name: code for code, name in TITLES.items()}
STATUSES = {"pending": "В очереди", "accepted": "Подтверждено", "corrected": "Исправлено", "rejected": "Отклонено"}
DECISIONS = {"accepted": "принять", "corrected": "исправить", "rejected": "отклонить"}
HEADERS = ["ID", "Название", "Автор", "Год", "Раздел 1", "Вероятность 1", "Раздел 2", "Вероятность 2",
           "Разделы выше порога", "Разброс MC Dropout", "На проверку", "Ключевые признаки", "Разделы по копии"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users (
 id INTEGER PRIMARY KEY, login TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
 password TEXT, generation INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS records (
 id INTEGER PRIMARY KEY, catalog_id TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
 author TEXT NOT NULL, year TEXT NOT NULL, first TEXT NOT NULL, p1 REAL NOT NULL,
 second TEXT NOT NULL, p2 REAL NOT NULL, above TEXT NOT NULL, spread REAL NOT NULL,
 flagged INTEGER NOT NULL, features TEXT NOT NULL, copies TEXT NOT NULL, search TEXT NOT NULL,
 state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','accepted','corrected','rejected')),
 labels TEXT NOT NULL DEFAULT '[]', note TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0,
 reviewer INTEGER REFERENCES users(id), reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS records_queue ON records(state,id);
CREATE INDEX IF NOT EXISTS records_priority ON records(flagged,state,id);
CREATE INDEX IF NOT EXISTS records_rubric ON records(first,state,id);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY, record INTEGER NOT NULL REFERENCES records(id), revision INTEGER NOT NULL,
 state TEXT NOT NULL, labels TEXT NOT NULL, note TEXT NOT NULL, actor INTEGER NOT NULL REFERENCES users(id),
 at TEXT NOT NULL, UNIQUE(record,revision)
);
CREATE INDEX IF NOT EXISTS events_record ON events(record,id);
CREATE TABLE IF NOT EXISTS bookmarks (
 actor INTEGER NOT NULL REFERENCES users(id), record INTEGER NOT NULL REFERENCES records(id),
 PRIMARY KEY(actor,record)
);
CREATE TABLE IF NOT EXISTS login_attempts (key TEXT PRIMARY KEY, since INTEGER NOT NULL, attempts INTEGER NOT NULL);
"""

def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def connect(path):
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db

@contextmanager
def write_transaction(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise

def normalize(text):
    return " ".join(text.casefold().replace("ё", "е").split())

def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise ValueError("Версия базы данных несовместима с приложением.")
        db.executescript(SCHEMA)
        db.execute("PRAGMA user_version=1")
        db.execute("INSERT OR IGNORE INTO meta VALUES('session_key',?)", (secrets.token_hex(48),))

def number(value):
    n = float(value)
    if not math.isfinite(n) or not 0 <= n <= 1:
        raise ValueError("Число вне диапазона от 0 до 1.")
    return n

def codes(value):
    return [CODES[x.strip()] for x in value.split(";") if x.strip()]

def import_data(path, source, workbook=None):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if not set(HEADERS) <= set(reader.fieldnames or []):
        raise ValueError("В CSV отсутствуют столбцы выгрузки рубрикатора.")
    with closing(connect(path)) as db, write_transaction(db):
        previous = db.execute("SELECT value FROM meta WHERE key='catalog_hash'").fetchone()
        if previous:
            if previous[0] != digest:
                raise ValueError("В базе уже есть другой выпуск каталога. Используйте отдельную базу для нового выпуска.")
            return db.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        total = 0
        for row in reader:
            try:
                cat, title, author, year, a, p1, b, p2, above, spread, flag, features, copies = [row[k] for k in HEADERS]
                if not cat.strip() or not title.strip() or flag not in ("да", "нет"):
                    raise ValueError("Недопустимое описание.")
                db.execute("""INSERT INTO records
                    (catalog_id,title,author,year,first,p1,second,p2,above,spread,flagged,features,copies,search)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (cat,title,author,year,CODES[a],number(p1),CODES[b],number(p2),json.dumps(codes(above)),
                     number(spread),flag=="да",features,json.dumps(codes(copies)),normalize(" ".join([cat,title,author,year]))))
                total += 1
            except (ValueError, KeyError, sqlite3.IntegrityError, AttributeError) as e:
                raise ValueError(f"Строка CSV {reader.line_num}: {e}") from e
        if not total:
            raise ValueError("Каталог пуст.")
        if workbook:
            import_existing_reviews(db, workbook)
        db.executemany("INSERT INTO meta VALUES(?,?)", [("catalog_hash",digest),("source",source.name),("imported_at",timestamp())])
        return total

def import_existing_reviews(db, book):
    from openpyxl import load_workbook
    wb = load_workbook(book, read_only=True, data_only=True)
    try:
        rows = wb["Предложения"].values
        header = list(next(rows))
        cols = [header.index(s) for s in ("ID","Решение библиографа","Раздел по решению библиографа","Комментарий")]
        actor = None
        mapping = {v:k for k,v in DECISIONS.items()}
        for data in rows:
            cat, decision, chosen, note = [data[i] for i in cols]
            if not any((decision, chosen, note)):
                continue
            r = db.execute("SELECT * FROM records WHERE catalog_id=?", (cat,)).fetchone()
            if not r or r["revision"]:
                raise ValueError(f"Неизвестный или повторный ID в книге: {cat}")
            state = mapping[str(decision).strip().casefold()] if decision else "pending"
            labels = [r["first"]] if state=="accepted" else codes(str(chosen or "")) if state=="corrected" else []
            if state=="corrected" and not labels:
                raise ValueError(f"Отсутствует исправленная рубрика: {cat}")
            if chosen and state not in ("corrected","accepted"):
                raise ValueError(f"Указана рубрика без подходящего решения: {cat}")
            if actor is None:
                actor = db.execute("INSERT INTO users(login,name) VALUES('@import','Импорт из Excel')").lastrowid
            save_review(db,r["id"],r["revision"],state,labels,str(note or ""),actor)
    finally:
        wb.close()

class Conflict(Exception):
    pass

def save_review(db, rid, revision, state, labels, note, actor):
    at, encoded = timestamp(), json.dumps(labels)
    changed = db.execute("""UPDATE records SET state=?,labels=?,note=?,revision=revision+1,reviewer=?,reviewed_at=?
                           WHERE id=? AND revision=?""", (state,encoded,note,actor,at,rid,revision))
    if changed.rowcount != 1:
        raise Conflict()
    db.execute("INSERT INTO events(record,revision,state,labels,note,actor,at) VALUES(?,?,?,?,?,?,?)",
               (rid,revision+1,state,encoded,note,actor,at))

def backup_database(path, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb"):
        pass
    try:
        with closing(connect(path)) as src, closing(sqlite3.connect(destination)) as dest:
            src.backup(dest)
            if dest.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Проверка резервной копии не прошла.")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
