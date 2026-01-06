from flask import Blueprint, render_template, request
from app.model import predict_from_excel

main = Blueprint("main", __name__)

@main.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        file = request.files.get("file")

        if not file:
            return "No file uploaded", 400

        results = predict_from_excel(file)
        return render_template("results.html", results=results)

    return render_template("upload.html")
