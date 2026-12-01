import csv
import io
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from openpyxl import Workbook, load_workbook
from werkzeug.security import generate_password_hash
from catalog import (HEADERS, TITLES, backup_database, connect, import_data, initialize)
from server import create_app


class ReviewAppTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.path=self.root/"catalog.sqlite3"
        self.csv=self.root/"catalog.csv"
        with self.csv.open("w",newline="",encoding="utf-8") as out:
            writer=csv.writer(out)
            writer.writerow(HEADERS)
            for i in range(29):
                writer.writerow([f"RGDB/{i}",f"Ёлка {i}","Автор",1973,TITLES["folk"],0.7,TITLES["prose"],0.2,
                                 TITLES["folk"],0.15 if i%2 else 0.02,"да" if i%2 else "нет","автор",TITLES["folk"]])
        initialize(self.path)
        import_data(self.path,self.csv)
        self.app=create_app(self.path)
        self.client=self.app.test_client()
        self.headers={"X-CSRF-Token":self.client.get("/api/session").json["csrf"]}

    def review(self,revision,state="accepted",labels=None,note=""):
        return self.client.post("/api/records/1/review",json=dict(revision=revision,state=state,labels=labels or [],note=note),
                                headers=self.headers)

    def test_real_catalog_paging_and_unicode_search(self):
        result=self.client.get("/api/records?q=ЕЛКА&focus=28").json
        self.assertEqual((result["total"],result["page"]),(29,3))
        self.assertIn(28,[r["id"] for r in result["items"]])
        self.assertEqual(self.client.get("/api/records?priority=1&rubric=folk").json["total"],14)
        self.assertEqual(self.client.get("/api/records?q=неттакого").json["total"],0)

    def test_review_reopen_history_and_restart(self):
        self.assertEqual(self.review(0).json["labels"],["folk"])
        self.assertEqual(self.review(1,"corrected",["prose","geo"],"Две темы").json["revision"],2)
        self.assertEqual(self.review(2,"pending").json["labels"],[])
        self.assertEqual(self.review(3,"rejected",note="Нужна другая рубрика").json["state"],"rejected")
        client=create_app(self.path).test_client()
        self.assertEqual(client.get("/api/stats").json["reviewed"],1)
        self.assertEqual(client.get("/api/records/1").json["revision"],4)
        self.assertEqual([r["state"] for r in client.get("/api/history?record=1").json["items"]],
                         ["rejected","pending","corrected","accepted"])

    def test_two_reviewers_cannot_overwrite(self):
        def submit(state):
            c=self.app.test_client()
            token=c.get("/api/session").json["csrf"]
            return c.post("/api/records/1/review",json={"state":state,"revision":0},headers={"X-CSRF-Token":token}).status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(submit,["accepted","rejected"])),[200,409])
        self.assertEqual(self.client.get("/api/history").json["total"],1)

    def test_validation_and_cross_site_requests(self):
        self.assertEqual(self.review(0,"corrected",["unknown"]).status_code,400)
        self.assertEqual(self.review(0,"corrected",["folk"]).status_code,400)
        self.assertEqual(self.review(0,note="a"*2001).status_code,400)
        self.assertEqual(self.client.post("/api/records/1/review",json={}).status_code,403)
        self.assertEqual(self.client.post("/api/records/1/review",json={},headers={**self.headers,"Origin":"https://other.invalid"}).status_code,403)
        self.assertEqual(self.client.get("/api/stats",headers={"Host":"other.invalid"}).status_code,400)
        self.assertEqual(self.client.get("/api/stats",environ_overrides={"REMOTE_ADDR":"192.0.2.1"}).status_code,403)
        self.assertEqual(self.client.get("/api/history").json["total"],0)

    def test_export_is_readable_and_preserves_text(self):
        self.review(0,"corrected",["geo","tech"],"=1+1")
        response=self.client.get("/api/export?scope=reviewed")
        wb=load_workbook(io.BytesIO(response.data))
        ws=wb["Предложения"]
        self.assertEqual(ws.max_row,2)
        self.assertEqual(ws["N2"].value,"исправить")
        self.assertEqual(ws["O2"].value,TITLES["geo"]+"; "+TITLES["tech"])
        self.assertEqual((ws["P2"].value,ws["P2"].data_type),("=1+1","s"))
        wb.close()

    def test_repeat_import_and_backup(self):
        self.review(0)
        self.assertEqual(import_data(self.path,self.csv),29)
        dest=self.root/"backup.sqlite3"
        backup_database(self.path,dest)
        with closing(connect(dest)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0],1)
        with self.assertRaises(FileExistsError):
            backup_database(self.path,dest)
        with self.csv.open("a",encoding="utf-8") as out:
            out.write("bad\n")
        with self.assertRaises(ValueError):
            import_data(self.path,self.csv)
        self.assertEqual(self.client.get("/api/stats").json["reviewed"],1)

    def test_failed_first_import_rolls_back(self):
        new=self.root/"other.sqlite3"
        initialize(new)
        rows=self.csv.read_bytes().splitlines()
        self.csv.write_bytes(b"\n".join(rows+[rows[1]]))
        with self.assertRaises(ValueError):
            import_data(new,self.csv)
        with closing(connect(new)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM records").fetchone()[0],0)

    def test_migrate_existing_excel_decision(self):
        new=self.root/"restored.sqlite3"
        initialize(new)
        wb=Workbook();ws=wb.active;ws.title="Предложения"
        ws.append(["ID","Решение библиографа","Раздел по решению библиографа","Комментарий"])
        ws.append(["RGDB/0","исправить",TITLES["geo"],"Из книги"])
        source=self.root/"decisions.xlsx";wb.save(source);wb.close()
        import_data(new,self.csv,source)
        r=create_app(new).test_client().get("/api/records/1").json
        self.assertEqual((r["labels"],r["note"],r["reviewer_name"]),(["geo"],"Из книги","Импорт из Excel"))

    def test_team_auth_and_private_bookmarks(self):
        with closing(connect(self.path)) as db:
            for login in ("one","two"):
                db.execute("INSERT INTO users(login,name,password) VALUES(?,?,?)",(login,login,generate_password_hash("test-only-pass")))
        app=create_app(self.path,"desk.example")
        url="https://desk.example"
        def signin(login):
            c=app.test_client()
            token=c.get("/api/session",base_url=url).json["csrf"]
            self.assertEqual(c.get("/api/records",base_url=url).status_code,401)
            result=c.post("/api/login",base_url=url,headers={"X-CSRF-Token":token},json={"login":login,"password":"test-only-pass"})
            self.assertEqual(result.status_code,200)
            return c,{"X-CSRF-Token":result.json["csrf"]}
        one,h=signin("one");two,_=signin("two")
        self.assertEqual(one.put("/api/records/1/bookmark",base_url=url,headers=h,json={"saved":True}).status_code,200)
        self.assertEqual(one.get("/api/records?scope=saved",base_url=url).json["total"],1)
        self.assertEqual(two.get("/api/records?scope=saved",base_url=url).json["total"],0)
        one.post("/api/records/1/review",base_url=url,headers=h,json={"state":"accepted","revision":0})
        self.assertEqual(two.get("/api/history",base_url=url).json["items"][0]["actor_name"],"one")
        self.assertEqual(one.post("/api/logout",headers=h,base_url=url,json={}).status_code,200)
        self.assertEqual(one.get("/api/records",base_url=url).status_code,401)


if __name__=="__main__":
    unittest.main()
