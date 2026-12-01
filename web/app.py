import argparse
import getpass
import os
import re
import sys
import threading
import webbrowser
from contextlib import closing
from datetime import date
from pathlib import Path
from urllib.request import urlopen
import json

from waitress import create_server
from werkzeug.security import generate_password_hash
from catalog import ROOT, DEFAULT_BOOK, DEFAULT_SOURCE, backup_database, connect, import_data, initialize, normalize
from server import create_app

def main():
    p=argparse.ArgumentParser(description="Кадротека — проверка рубрик диафильмов")
    p.add_argument("--db",type=Path,default=Path(os.environ.get("KADROTEKA_DB",ROOT/"data/catalog.sqlite3")))
    subs=p.add_subparsers(dest="command",required=True)
    serve=subs.add_parser("serve")
    serve.add_argument("--port",type=int,default=8765)
    serve.add_argument("--open",action="store_true")
    serve.add_argument("--team-host",help="Домен HTTPS-прокси для командного режима")
    imp=subs.add_parser("import")
    imp.add_argument("csv",type=Path)
    imp.add_argument("--workbook",type=Path)
    account=subs.add_parser("user")
    account.add_argument("login")
    account.add_argument("--name",required=True)
    backup=subs.add_parser("backup")
    backup.add_argument("destination",type=Path)
    a=p.parse_args()
    path=a.db.resolve()
    if a.command=="backup":
        if not path.is_file():
            p.error("Рабочая база не найдена.")
        backup_database(path,a.destination)
        print(a.destination.resolve());return
    initialize(path)
    if a.command=="import":
        print("Записей в каталоге:",import_data(path,a.csv,a.workbook));return
    if a.command=="user":
        name=normalize(a.login)
        if not re.fullmatch(r"[\w.-]{2,64}",name) or not 1<=len(a.name.strip())<=100:
            p.error("Проверьте логин и имя.")
        pw=getpass.getpass("Пароль (от 12 символов): ")
        if not 12<=len(pw)<=256 or pw!=getpass.getpass("Повторите пароль: "):
            p.error("Пароли не совпадают или длина недопустима.")
        with closing(connect(path)) as db:
            db.execute("""INSERT INTO users(login,name,password) VALUES(?,?,?) ON CONFLICT(login)
                          DO UPDATE SET name=excluded.name,password=excluded.password,generation=generation+1""",
                       (name,a.name.strip(),generate_password_hash(pw)))
        print("Учётная запись сохранена.");return
    if not 1<=a.port<=65535:
        p.error("Проверьте номер порта.")
    if a.team_host and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*",a.team_host):
        p.error("Укажите имя хоста без схемы и пути.")
    with closing(connect(path)) as db:
        existing=db.execute("SELECT value FROM meta WHERE key='catalog_hash'").fetchone()
        has_history=db.execute("SELECT 1 FROM events LIMIT 1").fetchone()
        if a.team_host and not db.execute("SELECT 1 FROM users WHERE password IS NOT NULL LIMIT 1").fetchone():
            p.error("Сначала создайте учётную запись командой user.")
    if not existing:
        if not DEFAULT_SOURCE.exists():
            p.error("Укажите выгрузку командой import перед первым запуском.")
        import_data(path,DEFAULT_SOURCE,DEFAULT_BOOK if DEFAULT_BOOK.exists() else None)
    if has_history:
        daily=path.parent/"backups"/(path.stem+"-"+date.today().isoformat()+".sqlite3")
        if not daily.exists():
            try:
                backup_database(path,daily)
            except FileExistsError:
                pass
    url=f"http://127.0.0.1:{a.port}/"
    app=create_app(path,a.team_host)
    try:
        server=create_server(app,host="127.0.0.1",port=a.port,threads=6,max_request_body_size=32768,
                             clear_untrusted_proxy_headers=True,expose_tracebacks=False,ident="Kadroteka")
    except OSError:
        if a.open and not a.team_host:
            try:
                with urlopen(url+"healthz",timeout=2) as response:
                    if json.load(response).get("service")=="kadroteka":
                        webbrowser.open(url);return
            except (OSError,ValueError):
                pass
        raise
    print("Кадротека:", "https://"+a.team_host if a.team_host else url, flush=True)
    if a.open and not a.team_host:
        threading.Timer(0.3,webbrowser.open,args=(url,)).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()

if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as e:
        print("Кадротека:",e,file=sys.stderr)
        sys.exit(1)
