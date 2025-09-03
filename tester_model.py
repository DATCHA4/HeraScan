import pickle

# Charger le modèle et le vectorizer
with open("model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)   # <-- Décompose le tuple

# Exemple : phrase à tester
phrase = "Tu es bête"

# Transformer la phrase en vecteur
X = vectorizer.transform([phrase])

# Faire la prédiction
prediction = model.predict(X)[0]

if prediction == 1:
    print("🚨 Cette phrase est du harcèlement.")
else:
    print("✅ Cette phrase est normale.")
