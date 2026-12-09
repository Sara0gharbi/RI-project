from pathlib import Path

DATA_DIR = Path("dataset")

files = ["MED.ALL", "MED.QRY", "MED.REL"]

for filename in files:
    path = DATA_DIR / filename

    if path.exists():
        content = path.read_text(encoding="latin-1")

        print(f"\n{filename}")
        print("Taille :", len(content), "caractères")
        print("Début du fichier :")
        print(content[:500])
    else:
        print(f"{filename} introuvable !")