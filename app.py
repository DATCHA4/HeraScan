from flask import Flask, render_template, request, redirect, url_for, session, flash
import json
import os
import pickle

app = Flask(__name__)
app.secret_key = "herascan_secret"

# Fichier pour sauvegarder les utilisateurs
USERS_FILE = "users.json"

# Charger le modèle IA
MODEL_PATH = r"C:\Users\USER\Desktop\COURS\MASTER\genie logiciel\HeraScan\model.pkl"
with open(MODEL_PATH, "rb") as f:
    model, vectorizer = pickle.load(f)

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        fullname = request.form.get("fullname")
        birthyear = request.form.get("birthyear")
        gender = request.form.get("gender")
        job = request.form.get("job")
        email = request.form.get("email")
        password = request.form.get("password")

        if not (fullname and birthyear and gender and job and email and password):
            flash("Veuillez remplir tous les champs.")
            return redirect(url_for("signup"))

        users = load_users()
        for user in users:
            if user["email"] == email:
                flash("Cet email est déjà utilisé.")
                return redirect(url_for("signup"))

        users.append({
            "fullname": fullname,
            "birthyear": birthyear,
            "gender": gender,
            "job": job,
            "email": email,
            "password": password
        })
        save_users(users)

        flash("Inscription réussie, vous pouvez vous connecter.")
        return redirect(url_for("login"))

    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        users = load_users()
        for user in users:
            if user["email"] == email and user["password"] == password:
                session["user"] = user["fullname"]
                return redirect(url_for("analyser"))

        flash("Email ou mot de passe incorrect.")
        return redirect(url_for("login"))

    return render_template("login.html")

@app.route("/analyser")
def analyser():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("analyse.html", user=session["user"])

@app.route("/detect", methods=["POST"])
def detect():
    if "user" not in session:
        return redirect(url_for("login"))

    texte = request.form.get("texte")
    resultat = ""

    if texte:
        X = vectorizer.transform([texte])
        prediction = model.predict(X)[0]
        if prediction == 1:
            resultat = "offensant"
        else:
            resultat = "sain"

    return render_template("analyse.html", user=session["user"], resultat=resultat)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)
