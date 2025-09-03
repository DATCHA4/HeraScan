import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')


# === 1. Jeu de données ===
phrases = [
    # --- Harcèlement (classe 1) ---
    "Tu es stupide", "Tu es un raté", "Personne ne veut de toi", "Tu es moche",
    "Je vais te frapper", "Tu ne vaux rien", "Tout le monde se moque de toi",
    "Tu es inutile", "Tu es faible", "Tu n’as aucun ami", "On va t’humilier",
    "Tu fais honte", "Tu es nul en tout", "Tu ne sers à rien", "Tu es un monstre",
    "On va t’insulter", "Tu es un bon à rien", "Personne ne t’aime",
    "Tu devrais avoir honte", "Tu es un fardeau", "On va te détruire",
    "Tu n’as aucune valeur", "Tu es une erreur", "Tout le monde te déteste",
    "Tu es dégoûtant", "Tu es ridicule", "Tu es pathétique", "On se moque de toi",
    "Tu n’es rien", "Tu es laid", "Tu es bête", "On va te frapper",
    "Tu n’es pas aimé", "Tu es une honte", "Personne ne veut être ton ami",
    "Tu es grotesque", "Tu es insupportable", "On t’évite parce que tu es nul",
    "Tu es inférieur", "Tu ne comptes pas", "Tu es méprisable", "Tu es détestable",
    "Tu es haï", "On va se venger de toi", "Tu es une catastrophe",
    "Tu n’apportes rien", "Tu es inutile à tout", "On va te ridiculiser",
    "Tu n’as aucune chance", "Tu es rejeté", "Tu n’as pas ta place ici",

    # --- Normales (classe 0) ---
    "Bonjour, comment vas-tu ?", "Bonne journée à toi", "Tu es mon ami",
    "Je suis fier de toi", "Tu as bien travaillé", "Merci beaucoup pour ton aide",
    "Félicitations pour ton succès", "Je te souhaite bonne chance", "Tu es gentil",
    "Tu es une bonne personne", "J’aime passer du temps avec toi",
    "Tu as fait un bon travail", "Je t’apprécie beaucoup", "Tu es drôle",
    "Je suis heureux de te voir", "Bon courage pour ton examen",
    "Tu es intelligent", "Merci pour ton soutien", "Tu as du talent",
    "Tu es une personne formidable", "Je suis content de toi",
    "Tu es fort", "Tu es courageux", "Tu es spécial", "Tu es inspirant",
    "Je crois en toi", "Tu es respecté", "Tu es apprécié",
    "Tu es incroyable", "Tu es généreux", "Tu es honnête",
    "Tu es poli", "Tu es attentionné", "Tu es brillant", "Tu es unique",
    "Tu es positif", "Tu es souriant", "Tu es motivé", "Tu es responsable",
    "Tu es digne de confiance", "Tu es bienveillant", "Tu es respectueux",
    "Tu es sage", "Tu es charmant", "Tu es talentueux", "Tu es humble",
    "Tu es ouvert d’esprit", "Tu es compréhensif", "Tu es sympathique"
]

labels = [1]*50 + [0]*50  # 50 offensants (1), 50 normaux (0)

# Vérification
print(f"[INFO] Nombre de phrases : {len(phrases)}, Nombre de labels : {len(labels)}")

# === 2. Vectorisation ===
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(phrases)
y = labels

# === 3. Split train / test ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === 4. Entraînement initial ===
model = LogisticRegression()
model.fit(X_train, y_train)

# === 5. Évaluation ===
y_pred = model.predict(X_test)
print("\n[INFO] Rapport de classification (train/test split) :")

print(classification_report(y_test, y_pred))

# === 6. Réentraîner sur toutes les données ===
model = LogisticRegression()
model.fit(X, y)

# === 7. Sauvegarde du modèle ===
save_path = r"C:\Users\USER\Desktop\COURS\MASTER\genie logiciel\HeraScan\model.pkl"
with open(save_path, "wb") as f:
    pickle.dump((model, vectorizer), f)

print(f"Modèle final entraîné et sauvegardé : {save_path}")

# === 8. Test rapide sur quelques phrases ===
tests = ["Tu es stupide", "Je suis fier de toi", "Tu es moche", "Tu es incroyable"]
for phrase in tests:
    X_test = vectorizer.transform([phrase])
    prediction = model.predict(X_test)[0]
    print(f"[INFO] '{phrase}' → {'Harcèlement' if prediction == 1 else 'Normal'}")
