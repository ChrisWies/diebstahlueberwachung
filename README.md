# Diebstahlüberwachung (Prototyp)

Lokale Echtzeit-Kameraüberwachung für Windows-Notebooks mit Live-Anzeige im Webbrowser.

## Funktionen
1. **Personenerkennung (Grüner Rahmen):** Erkennt Personen im statischen Kamerabild via **YOLO11n** und zeichnet einen grünen Rahmen.
2. **Hand-Tracking:** Verfolgt Hände und Fingerspitzen via **MediaPipe Hands**.
3. **3-Parameter-Greiferkennung & Alarm:**
   - **1. Handposition:** Prüft, ob sich eine Hand in der definierten **Schutzzone** befindet (direkt per Maus im Browser aufziehbar).
   - **2. Greifgeste:** Berechnet aus Daumen und Fingerspitzen, ob die Hand eine Greifbewegung ausführt.
   - **3. Verweildauer:** Löst erst Alarm aus, wenn Handposition + Greifgeste für die eingestellte Zeit (z. B. `0.8 s`) anhalten.
4. **Live-Webbrowser-Ansicht:** Zeigt das Kamerabild inkl. grünem Rahmen, Handpunkten, Schutzzone, Live-Parametern, Alarm-Ton und gespeicherten Beweis-Snapshots (`alerts/`).

## Start unter Windows (Notebook)
1. **Python 3.10 – 3.12** installieren (bei Installation *"Add Python to PATH"* anhaken).
2. Doppelklick auf **`start_windows.bat`**.
   - Beim ersten Start wird automatisch eine virtuelle Umgebung (`.venv`) erstellt und alle Pakete installiert.
   - Danach öffnet sich der Browser automatisch unter **http://127.0.0.1:8000**.

## Manueller Start (Terminal / PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Dann im Browser öffnen: `http://127.0.0.1:8000`
