import html
import io
import re
import sys
from datetime import datetime
from email import policy
from email.parser import BytesParser
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

import numpy as np
import zxingcpp

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


def _normalize_timestamp(raw_date: str) -> str:
    """Convert email/PDF date strings to a standard ISO timestamp."""
    if not raw_date:
        return ""
    raw_date = raw_date.strip()
    try:
        dt = parsedate_to_datetime(raw_date)
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt.isoformat(timespec="seconds")
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(raw_date.replace("Z", ""))
        return dt.isoformat(timespec="seconds")
    except Exception:
        return raw_date


def _extract_email(raw_value: str) -> str:
    _, addr = parseaddr(raw_value or "")
    return (addr or raw_value or "").strip()


def _decode_qr_from_bgr(img_bgr: np.ndarray) -> tuple[list[str], str]:
    """Decode QR codes using OpenCV preprocessing + zxing-cpp (+ OpenCV fallback)."""
    if img_bgr is None or img_bgr.size == 0:
        return [], "none"

    found: list[str] = []
    decoder = "none"

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Primary decode: zxing-cpp on grayscale image
    for res in zxingcpp.read_barcodes(gray):
        text = (res.text or "").strip()
        if text and text not in found:
            found.append(text)
            decoder = "zxing-cpp"

    # 2. Retry with OpenCV Otsu thresholding for blurry/low-contrast QRs
    if not found:
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for res in zxingcpp.read_barcodes(thresh):
            text = (res.text or "").strip()
            if text and text not in found:
                found.append(text)
                decoder = "opencv+zxing-cpp"

    # 3. Fallback: OpenCV QRCodeDetector
    if not found:
        detector = cv2.QRCodeDetector()
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(img_bgr)
        if ok and decoded_info:
            for item in decoded_info:
                text = (item or "").strip()
                if text and text not in found:
                    found.append(text)
                    decoder = "opencv"
        else:
            single, _, _ = detector.detectAndDecode(img_bgr)
            single = (single or "").strip()
            if single:
                found.append(single)
                decoder = "opencv"

    return found, decoder


def _decode_qr_from_pil(pil_img) -> tuple[list[str], str]:
    """Decode QR codes using Pillow + zxing-cpp (lightweight serverless path)."""
    if pil_img is None or pil_img.size[0] == 0 or pil_img.size[1] == 0:
        return [], "none"

    found: list[str] = []
    decoder = "none"

    gray = pil_img.convert("L")

    # 1. Primary decode: zxing-cpp on grayscale PIL image
    for res in zxingcpp.read_barcodes(gray):
        text = (res.text or "").strip()
        if text and text not in found:
            found.append(text)
            decoder = "zxing-cpp"

    # 2. Retry with autocontrast for low-contrast QRs
    if not found and ImageOps is not None:
        boosted = ImageOps.autocontrast(gray)
        for res in zxingcpp.read_barcodes(boosted):
            text = (res.text or "").strip()
            if text and text not in found:
                found.append(text)
                decoder = "pillow+zxing-cpp"

    # 3. Retry with simple mean threshold via NumPy
    if not found:
        arr = np.asarray(gray, dtype=np.uint8)
        bw = (arr > float(np.mean(arr))).astype(np.uint8) * 255
        for res in zxingcpp.read_barcodes(bw):
            text = (res.text or "").strip()
            if text and text not in found:
                found.append(text)
                decoder = "pillow+zxing-cpp"

    return found, decoder


def _decode_image_bytes(raw_bytes: bytes) -> tuple[list[str], str]:
    if cv2 is not None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return _decode_qr_from_bgr(img_bgr)
    if Image is None:
        raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is installed to decode images.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _decode_qr_from_pil(img.copy())
    except Exception:
        return [], "none"


def _extract_headers_from_text(text: str) -> dict[str, str]:
    sender = re.search(r"(?im)^From:\s*(.+)$", text)
    recipient = re.search(r"(?im)^To:\s*(.+)$", text)
    date_match = re.search(r"(?im)^Date:\s*(.+)$", text)
    subject = re.search(r"(?im)^Subject:\s*(.+)$", text)
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return {
        "sender": _extract_email(sender.group(1)) if sender else "",
        "recipient": _extract_email(recipient.group(1)) if recipient else "",
        "timestamp": _normalize_timestamp(date_match.group(1)) if date_match else "",
        "subject": subject.group(1).strip() if subject else first_line[:120],
    }


def _scan_pdf(raw_bytes: bytes, filename: str) -> dict:
    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    text_parts: list[str] = []
    qr_urls: list[str] = []
    decoders: list[str] = []

    try:
        for page in doc:
            text_parts.append(page.get_text())
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            if cv2 is not None:
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                if pix.n == 3:
                    img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                elif pix.n == 1:
                    img_bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                else:
                    img_bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                urls, dec = _decode_qr_from_bgr(img_bgr)
            elif Image is not None:
                mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(pix.n, "RGB")
                pil_img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
                urls, dec = _decode_qr_from_pil(pil_img)
            else:
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                urls, dec = [], "none"
                for res in zxingcpp.read_barcodes(arr):
                    text = (res.text or "").strip()
                    if text and text not in urls:
                        urls.append(text)
                        dec = "zxing-cpp"
            for u in urls:
                if u not in qr_urls:
                    qr_urls.append(u)
            if dec != "none" and dec not in decoders:
                decoders.append(dec)
    finally:
        doc.close()

    full_text = "\n".join(text_parts).strip()
    meta = _extract_headers_from_text(full_text)
    return {
        "filename": filename,
        "file_type": "pdf",
        "sender": meta["sender"],
        "recipient": meta["recipient"],
        "subject": meta["subject"],
        "timestamp": meta["timestamp"],
        "text": full_text,
        "qr_urls": qr_urls,
        "qr_count": len(qr_urls),
        "decoder_used": ", ".join(decoders) if decoders else "none",
    }


def _scan_eml(raw_bytes: bytes, filename: str) -> dict:
    msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    text_parts: list[str] = []
    qr_urls: list[str] = []
    decoders: list[str] = []

    for part in msg.walk():
        ctype = part.get_content_type()
        disp = part.get_content_disposition()
        payload = part.get_payload(decode=True)
        if not payload:
            continue

        if ctype == "text/plain" and disp != "attachment":
            charset = part.get_content_charset() or "utf-8"
            text_parts.append(payload.decode(charset, errors="replace"))
        elif ctype == "text/html" and disp != "attachment":
            charset = part.get_content_charset() or "utf-8"
            raw_html = payload.decode(charset, errors="replace")
            cleaned = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
            text_parts.append(re.sub(r"\s+", " ", cleaned).strip())
        elif ctype.startswith("image/"):
            urls, dec = _decode_image_bytes(payload)
            for u in urls:
                if u not in qr_urls:
                    qr_urls.append(u)
            if dec != "none" and dec not in decoders:
                decoders.append(dec)
        elif ctype == "application/pdf":
            pdf_res = _scan_pdf(payload, part.get_filename() or "attachment.pdf")
            text_parts.append(pdf_res["text"])
            for u in pdf_res["qr_urls"]:
                if u not in qr_urls:
                    qr_urls.append(u)
            if pdf_res["decoder_used"] != "none" and pdf_res["decoder_used"] not in decoders:
                decoders.append(pdf_res["decoder_used"])

    subject = str(msg.get("Subject", "")).strip()
    body_text = "\n".join(text_parts).strip()
    full_text = f"{subject}\n{body_text}".strip() if subject else body_text

    return {
        "filename": filename,
        "file_type": "eml",
        "sender": _extract_email(str(msg.get("From", ""))),
        "recipient": _extract_email(str(msg.get("To", ""))),
        "subject": subject,
        "timestamp": _normalize_timestamp(str(msg.get("Date", ""))),
        "text": full_text,
        "qr_urls": qr_urls,
        "qr_count": len(qr_urls),
        "decoder_used": ", ".join(decoders) if decoders else "none",
    }


def scan_artifact(raw_bytes: bytes, filename: str) -> dict:
    """Scan an uploaded PDF, EML, or image file safely offline."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _scan_pdf(raw_bytes, filename)
    if ext == ".eml":
        return _scan_eml(raw_bytes, filename)
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        urls, dec = _decode_image_bytes(raw_bytes)
        return {
            "filename": filename,
            "file_type": "image",
            "sender": "",
            "recipient": "",
            "subject": f"Image upload: {filename}",
            "timestamp": "",
            "text": "",
            "qr_urls": urls,
            "qr_count": len(urls),
            "decoder_used": dec,
        }
    raise ValueError(f"Unsupported file type: {ext}. Upload a .pdf, .eml, or image.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data_dir = Path("data")
    for file_path in sorted(data_dir.iterdir()):
        if file_path.suffix.lower() in {".pdf", ".eml"}:
            result = scan_artifact(file_path.read_bytes(), file_path.name)
            print(f"[{result['filename']}] To: {result['recipient']} | Time: {result['timestamp']}")
            print(f"  QR URLs ({result['decoder_used']}): {result['qr_urls']}")