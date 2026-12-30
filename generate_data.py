import csv
import io
import random
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

import qrcode

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
random.seed(42)


def make_qr_bytes(url: str) -> bytes:
    img = qrcode.make(url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(filename: str, lines: list[str], qr_url: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((50, y), line, fontsize=12)
        y += 22
    qr_bytes = make_qr_bytes(qr_url)
    rect = pymupdf.Rect(50, y + 20, 250, y + 220)
    page.insert_image(rect, stream=qr_bytes)
    doc.save(str(DATA_DIR / filename))
    doc.close()


def make_eml(
    filename: str,
    sender: str,
    recipient: str,
    subject: str,
    date_header: str,
    body: str,
    qr_url: str,
) -> None:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = subject
    msg["Date"] = date_header
    msg.set_content(body)
    msg.add_attachment(
        make_qr_bytes(qr_url),
        maintype="image",
        subtype="png",
        filename="verify_qr.png",
    )
    (DATA_DIR / filename).write_bytes(msg.as_bytes())


# 1. English Quishing PDF
make_pdf(
    "sample_kyc_en.pdf",
    [
        "URGENT: Bank KYC Verification Required",
        "From: alerts@sbi-kyc-notice.example",
        "To: rahul@company.example",
        "Date: 2026-12-29T14:00:00",
        "",
        "Dear Customer,",
        "Your account will be suspended within 24 hours unless you verify KYC.",
        "Scan the QR code below immediately to avoid account block and UPI freeze.",
    ],
    "http://192.0.2.45/sbi-kyc-verify-urgent-login?user=rahul",
)

# 2. Hindi Quishing Email (.eml)
make_eml(
    "sample_kyc_hi.eml",
    "support@upi-kyc-update.example",
    "priya@company.example",
    "तुरंत सूचना: आपका KYC अपडेट करें वरना खाता बंद होगा",
    "Tue, 29 Dec 2026 15:10:00 +0530",
    "प्रिय ग्राहक,\n\nआपका बैंक खाता और UPI 24 घंटे में बंद हो जाएगा। कृपया नीचे दिए गए QR कोड को तुरंत स्कैन करके अपना KYC अपडेट करें।\n",
    "http://upi-kyc-update-alert.login.example/verify-account/19283",
)

# 3. Marathi Quishing Email (.eml)
make_eml(
    "sample_kyc_mr.eml",
    "security@mahabank-alert.example",
    "amit@company.example",
    "तात्काळ: तुमचे बँक खाते बंद होईल - KYC पूर्ण करा",
    "Tue, 29 Dec 2026 16:00:00 +0530",
    "प्रिय ग्राहक,\n\nतुमचे बँक खाते आणि UPI सेवा तात्काळ बंद होईल. खाते वाचवण्यासाठी खालील QR कोड लगेच स्कॅन करून KYC पूर्ण करा.\n",
    "http://mahabank-kyc-urgent-check.example/reset-pin?id=amit&confirm=1",
)

# 4. Safe Normal PDF
make_pdf(
    "sample_safe_invite.pdf",
    [
        "Annual Developer Meetup 2026",
        "From: events@company.example",
        "To: neha@company.example",
        "Date: 2026-12-29T11:30:00",
        "",
        "Hi Neha,",
        "Thanks for registering for the community meetup this Saturday.",
        "Scan the QR code below to view the agenda and venue map.",
    ],
    "https://example.org/annual-meetup-agenda",
)

# 5. Synthetic Login Logs (normal baseline + impossible-travel attacks)
users = [
    ("rahul@company.example", "Mumbai", "India", 19.0760, 72.8777, "Windows-Chrome", "103.21.124."),
    ("priya@company.example", "Pune", "India", 18.5204, 73.8567, "Mac-Safari", "49.36.88."),
    ("amit@company.example", "Mumbai", "India", 19.0760, 72.8777, "Android-App", "106.193.44."),
    ("neha@company.example", "Bengaluru", "India", 12.9716, 77.5946, "Windows-Edge", "117.205.12."),
]

rows = []
base = datetime(2026, 12, 22, 9, 0, 0)
for day in range(8):
    for user, city, country, lat, lon, device, ip_prefix in users:
        for _ in range(2):
            ts = base + timedelta(
                days=day,
                hours=random.randint(0, 9),
                minutes=random.randint(0, 59),
            )
            rows.append(
                [
                    user,
                    ts.isoformat(),
                    city,
                    country,
                    round(lat + random.uniform(-0.02, 0.02), 4),
                    round(lon + random.uniform(-0.02, 0.02), 4),
                    device,
                    f"{ip_prefix}{random.randint(10, 200)}",
                    "success",
                ]
            )

# Normal logins shortly before phishing emails + suspicious logins shortly after
rows.extend([
    ["rahul@company.example", "2026-12-29T13:45:00", "Mumbai", "India", 19.0760, 72.8777, "Windows-Chrome", "103.21.124.55", "success"],
    ["rahul@company.example", "2026-12-29T14:09:00", "Moscow", "Russia", 55.7558, 37.6173, "Linux-Unknown", "198.51.100.77", "success"],
    ["priya@company.example", "2026-12-29T14:55:00", "Pune", "India", 18.5204, 73.8567, "Mac-Safari", "49.36.88.21", "success"],
    ["priya@company.example", "2026-12-29T15:22:00", "Lagos", "Nigeria", 6.5244, 3.3792, "Unknown-Browser", "203.0.113.19", "success"],
    ["amit@company.example", "2026-12-29T15:50:00", "Mumbai", "India", 19.0760, 72.8777, "Android-App", "106.193.44.81", "success"],
    ["amit@company.example", "2026-12-29T16:12:00", "Berlin", "Germany", 52.5200, 13.4050, "Unknown-Linux", "192.0.2.201", "success"],
    ["neha@company.example", "2026-12-29T11:45:00", "Bengaluru", "India", 12.9716, 77.5946, "Windows-Edge", "117.205.12.90", "success"],
])

rows.sort(key=lambda r: r[1])

with open(DATA_DIR / "login_logs.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["user_email", "timestamp", "city", "country", "lat", "lon", "device", "ip_address", "status"])
    writer.writerows(rows)

print("Sample data generated successfully inside data/:")
for p in sorted(DATA_DIR.iterdir()):
    print(f" - {p.name} ({p.stat().st_size} bytes)")