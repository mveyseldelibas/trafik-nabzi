"""Basit XLSX okuyucu (openpyxl olmadan): python xlsx_oku.py DOSYA -> her sayfanın satırları (liste)"""
import re, sys, zipfile, xml.etree.ElementTree as ET
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
def oku(yol):
    z = zipfile.ZipFile(yol)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml")); rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    hedef = {r.get("Id"): r.get("Target") for r in rel}
    out = {}
    for s in wb.find("m:sheets", NS):
        yolu = "xl/" + hedef[s.get("{%s}id" % NS["r"])].lstrip("/").replace("xl/", "")
        satirlar = []
        for row in ET.fromstring(z.read(yolu)).iter("{%s}row" % NS["m"]):
            r = {}
            for c in row.findall("m:c", NS):
                col = re.match(r"[A-Z]+", c.get("r")).group(); v = c.find("m:v", NS); t = c.get("t")
                if v is None:
                    is_ = c.find("m:is", NS); val = "".join(x.text or "" for x in is_.iter("{%s}t" % NS["m"])) if is_ is not None else None
                else:
                    val = ss[int(v.text)] if t == "s" else v.text
                r[col] = val
            satirlar.append(r)
        out[s.get("name")] = satirlar
    return out
if __name__ == "__main__":
    for ad, rows in oku(sys.argv[1]).items():
        print("==", ad, len(rows))
        for r in rows[:8]: print(r)
