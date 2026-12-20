import io, os, smtplib, tempfile
from datetime import datetime, timezone
from email.message import EmailMessage
from functools import wraps
import cv2, numpy as np
from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect
from fpdf import FPDF
from werkzeug.security import check_password_hash, generate_password_hash
import detector

app = Flask(__name__)
url = os.getenv("DATABASE_URL", "sqlite:///vision360.db").replace("postgres://", "postgresql://", 1)
prod = bool(os.getenv("RENDER"))
app.config.update(SQLALCHEMY_DATABASE_URI=url, SECRET_KEY=os.environ["SECRET_KEY"] if prod else "dev-only",
                  MAX_CONTENT_LENGTH=50 * 1024 * 1024, SESSION_COOKIE_SECURE=prod, SESSION_COOKIE_SAMESITE="Lax")
db = SQLAlchemy(app); CSRFProtect(app); login = LoginManager(app); login.login_view = "signin"
ROLES = ["admin", "manager", "safety", "operator", "client"]
STATUSES = ["Open", "Under Review", "Assigned", "Resolved", "Closed"]
now = lambda: datetime.now(timezone.utc).replace(tzinfo=None)
Col, Int, Str, Fk = db.Column, db.Integer, db.String, db.ForeignKey

class User(UserMixin, db.Model):
    id = Col(Int, primary_key=True); org = Col(Str(100), nullable=False); email = Col(Str(200), unique=True, nullable=False)
    password = Col(Str(300)); role = Col(Str(20)); site_id = Col(Int)  # clients see only this site
class Site(db.Model):
    id = Col(Int, primary_key=True); org = Col(Str(100)); name = Col(Str(150))
class Analysis(db.Model):
    id = Col(Int, primary_key=True); site_id = Col(Fk("site.id")); filename = Col(Str(200)); created = Col(db.DateTime, default=now)
    total = Col(Int); compliant = Col(Int); non_compliant = Col(Int); uncertain = Col(Int); engine = Col(Str(100))
    evidence = Col(db.LargeBinary); site = db.relationship(Site)
class Incident(db.Model):
    id = Col(Int, primary_key=True); analysis_id = Col(Fk("analysis.id")); title = Col(Str(150)); severity = Col(Str(20))
    status = Col(Str(20), default="Open"); video_time = Col(Str(20)); history = Col(db.Text, default="")
    evidence = Col(db.LargeBinary); analysis = db.relationship(Analysis, backref="incidents")
class Notification(db.Model):
    id = Col(Int, primary_key=True); user_id = Col(Fk("user.id")); message = Col(Str(300)); email_status = Col(Str(60)); created = Col(db.DateTime, default=now)

@login.user_loader
def load(i): return db.session.get(User, int(i))

def roles(*allowed):
    def deco(f):
        @wraps(f)
        @login_required
        def inner(*a, **k):
            if current_user.role not in allowed: abort(403)
            return f(*a, **k)
        return inner
    return deco

def my_sites():
    q = Site.query.filter_by(org=current_user.org)
    return q.filter_by(id=current_user.site_id) if current_user.role == "client" else q
def site_ids(): return [s.id for s in my_sites()]
def owned(model, i):
    obj = db.get_or_404(model, i)
    a = obj if model is Analysis else obj.analysis
    if a.site_id not in site_ids(): abort(404)
    return obj

def send_mail(to, text, image):
    if not os.getenv("SMTP_HOST"): return "not configured"
    m = EmailMessage(); m["Subject"] = "VISION360 AI - Construction Safety Alert"; m["From"] = os.environ["SMTP_FROM"]; m["To"] = to
    m.set_content(text + "\n\nAI detection. Please review the evidence before taking action.")
    if image: m.add_attachment(image, maintype="image", subtype="jpeg", filename="evidence.jpg")
    try:
        with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", 587)), timeout=15) as s:
            s.starttls(); s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"]); s.send_message(m)
        return "accepted by mail server"
    except Exception:
        app.logger.exception("email failed"); return "failed"

def notify(site, text, image=None, email=True):
    for u in User.query.filter(User.org == site.org, User.role.in_(["admin", "manager", "safety", "client"])):
        if u.role == "client" and u.site_id != site.id: continue
        db.session.add(Notification(user_id=u.id, message=text, email_status=send_mail(u.email, text, image) if email else "in-app only"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form; org, email = f["org"].strip(), f["email"].strip().lower()
        if len(f["password"]) < 8 or not org: flash("Enter an organization and a password of 8+ characters.")
        elif User.query.filter((User.email == email) | (User.org == org)).first(): flash("That email or organization already exists.")
        else:
            u = User(org=org, email=email, role="admin", password=generate_password_hash(f["password"]))
            db.session.add(u); db.session.commit(); login_user(u); return redirect("/")
    return render_template("auth.html", register=True)

@app.route("/login", methods=["GET", "POST"])
def signin():
    if request.method == "POST":
        u = User.query.filter_by(email=request.form["email"].strip().lower()).first()
        if u and check_password_hash(u.password, request.form["password"]): login_user(u); return redirect("/")
        flash("Email or password is incorrect.")
    return render_template("auth.html", register=False)

@app.post("/logout")
def signout(): logout_user(); return redirect("/login")

@app.route("/")
@login_required
def dashboard():
    items = Analysis.query.filter(Analysis.site_id.in_(site_ids())).order_by(Analysis.id.desc()).all()
    incidents = [i for a in items for i in a.incidents]
    c, n = sum(a.compliant for a in items), sum(a.non_compliant for a in items)
    stats = {"Sites": len(site_ids()), "Uploads": len(items), "People detected": sum(a.total for a in items),
             "PPE compliance": f"{100*c/(c+n):.0f}%" if c + n else "No data",
             "Unresolved incidents": sum(i.status not in ("Resolved", "Closed") for i in incidents)}
    notes = Notification.query.filter_by(user_id=current_user.id).order_by(Notification.id.desc()).limit(10).all()
    return render_template("dashboard.html", stats=stats, items=items[:20], incidents=incidents[:30], sites=my_sites().all(), notes=notes, roles=ROLES)

@app.post("/sites")
@roles("admin", "manager")
def add_site():
    db.session.add(Site(org=current_user.org, name=request.form["name"][:150])); db.session.commit(); return redirect("/")

@app.post("/users")
@roles("admin")
def add_user():
    f = request.form; email, role = f["email"].strip().lower(), f["role"]
    site = my_sites().filter_by(id=f.get("site_id", type=int)).first()
    if role not in ROLES or len(f["password"]) < 8 or User.query.filter_by(email=email).first() or (role == "client" and not site):
        flash("Check the email, password (8+ characters) and the client's site.")
    else:
        db.session.add(User(org=current_user.org, email=email, role=role, site_id=site.id if site else None, password=generate_password_hash(f["password"])))
        db.session.commit(); flash("User added.")
    return redirect("/")

def frames(upload):
    """Yield (timestamp, frame). Videos are sampled every 2 seconds."""
    ext = upload.filename.rsplit(".", 1)[-1].lower()
    if ext in ("jpg", "jpeg", "png"):
        img = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is not None: yield "", img
    elif ext == "mp4":
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            upload.save(tmp.name); cap = cv2.VideoCapture(tmp.name); fps = cap.get(cv2.CAP_PROP_FPS) or 25
            for n in range(int(os.getenv("MAX_FRAMES", 30))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 2 * fps)); ok, img = cap.read()
                if not ok: break
                yield f"{n*2//60:02d}:{n*2%60:02d}", img
            cap.release()

@app.post("/analyze")
@roles("admin", "manager", "safety", "operator")
def analyze():
    site = my_sites().filter_by(id=request.form.get("site_id", type=int)).first_or_404()
    upload = request.files["file"]; peak = None; violations = {}
    try:
        for stamp, img in frames(upload):
            r = detector.analyze(img)
            if peak is None or len(r["people"]) > len(peak["people"]): peak = r
            for item in detector.REQUIRED:
                count = sum(p["ppe"].get(item) == "no" for p in r["people"])
                if count > violations.get(item, (0,))[0]: violations[item] = (count, stamp, r["image"])
    except Exception:
        app.logger.exception("analysis failed"); peak = None
    if peak is None:
        flash("Analysis failed. Use a valid JPG, PNG or MP4 and check the model settings."); return redirect("/")
    count = lambda s: sum(p["status"] == s for p in peak["people"])
    a = Analysis(site=site, filename=upload.filename[:200], total=len(peak["people"]), compliant=count("compliant"),
                 non_compliant=count("non_compliant"), uncertain=count("uncertain"), engine=peak["engine"], evidence=peak["image"])
    db.session.add(a)
    for item, (num, stamp, image) in violations.items():
        title = f"Possible missing {item} ({num})"; severity = "High" if item == "helmet" else "Medium"
        db.session.add(Incident(analysis=a, title=title, severity=severity, video_time=stamp, evidence=image))
        notify(site, f"{site.name}: {title}. Severity {severity}. {now():%Y-%m-%d %H:%M} UTC. {stamp}", image)
    notify(site, f"{site.name}: analysis of {a.filename} completed.", email=False)
    db.session.commit()
    return redirect(url_for("report", i=a.id))

@app.route("/reports/<int:i>")
@login_required
def report(i): return render_template("report.html", a=owned(Analysis, i))

@app.route("/evidence/<kind>/<int:i>")
@login_required
def evidence(kind, i):
    return send_file(io.BytesIO(owned(Incident if kind == "incident" else Analysis, i).evidence), mimetype="image/jpeg")

@app.route("/reports/<int:i>.pdf")
@login_required
def pdf(i):
    a = owned(Analysis, i); d = FPDF(); d.add_page()
    safe = lambda t: t.encode("latin-1", "replace").decode("latin-1")
    def line(t, size=11):
        d.set_font("Helvetica", size=size); d.multi_cell(0, 7, safe(t), new_x="LMARGIN", new_y="NEXT")
    line("VISION360 AI - Construction Site Safety Analysis", 16)
    for t in [f"Site: {a.site.name}", f"File: {a.filename}", f"Analyzed: {a.created:%Y-%m-%d %H:%M} UTC", f"Engine: {a.engine}",
              f"People detected: {a.total}", f"Compliant: {a.compliant}", f"Non-compliant: {a.non_compliant}", f"Uncertain: {a.uncertain}"]: line(t)
    for x in a.incidents: line(f"{x.severity}: {x.title} {x.video_time} [{x.status}] - Review footage and enforce PPE rules.")
    line("Smoking, zone and machinery hazards are not analyzed. Results require human review.")
    d.image(io.BytesIO(a.evidence), w=180)
    return send_file(io.BytesIO(bytes(d.output())), mimetype="application/pdf", as_attachment=True, download_name=f"report-{i}.pdf")

@app.post("/incidents/<int:i>")
@roles("admin", "manager", "safety")
def update_incident(i):
    x = owned(Incident, i); status = request.form["status"]
    if status not in STATUSES: abort(400)
    x.status = status
    x.history += f"{now():%Y-%m-%d %H:%M} {current_user.email}: {status}. {request.form.get('comment', '')[:300]}\n"
    if status == "Resolved": notify(x.analysis.site, f"Incident #{x.id} resolved: {x.title}")
    db.session.commit(); return redirect(url_for("report", i=x.analysis_id))

with app.app_context(): db.create_all()
