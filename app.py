import os
import io
import json
import math
import random
import string
from pathlib import Path
from datetime import datetime, timedelta

import fitz  # PyMuPDF
import numpy as np
from faker import Faker
from PIL import Image, ImageFilter

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.pdfgen import canvas


# ============================================================
# CONFIG
# ============================================================

OUTPUT_DIR = "synthetic_lab_forms"
TEMPLATE_PDF_NAME = "lab_test_order_form_template.pdf"
NUM_SAMPLES = 200
IMAGE_DPI = 180

# Turn these on/off
ENABLE_IMAGE_AUGMENTATION = True
ENABLE_TEXT_JITTER = True
ENABLE_FONT_VARIATION = True
ENABLE_CHECKBOX_VARIATION = True

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

fake = Faker()
Faker.seed(SEED)

PAGE_WIDTH, PAGE_HEIGHT = letter

# Reportlab fonts commonly available
FONT_REGULARS = ["Helvetica", "Times-Roman", "Courier"]
FONT_BOLDS = ["Helvetica-Bold", "Times-Bold", "Courier-Bold"]

# Output folders
PDF_DIR = "pdfs"
IMG_DIR = "images"
LABEL_DIR = "labels"

# ============================================================
# DATA POOLS
# ============================================================

AVAILABLE_TESTS = [
    "CBC",
    "CMP",
    "BMP",
    "Lipid Panel",
    "Electrolyte Panel",
    "Liver Function Tests",
    "Kidney Function Panel",
    "TSH",
    "Hemoglobin A1c",
    "Urinalysis",
    "Iron Studies",
    "PT/INR",
    "PTT",
]

OTHER_TESTS = [
    "Ferritin",
    "B12",
    "Folate",
    "Magnesium",
    "Vitamin B6",
    "D-Dimer",
    "CRP",
    "PSA",
]

CLINICAL_NOTES = [
    "Routine wellness screening and baseline lab evaluation.",
    "Fatigue and dizziness; rule out anemia and thyroid dysfunction.",
    "Follow-up for diabetes management and glycemic monitoring.",
    "Hyperlipidemia follow-up with cardiovascular risk screening.",
    "Pre-operative laboratory workup and coagulation testing.",
    "Renal function monitoring due to hypertension.",
    "Suspected liver function abnormality; repeat chemistry panel.",
    "Urinary symptoms; screen for infection and related abnormalities.",
    "Vitamin deficiency evaluation with persistent fatigue.",
    "General medical review and preventive care panel.",
]

INSURANCE_COMPANIES = [
    "Blue Cross Blue Shield",
    "Aetna",
    "Cigna",
    "UnitedHealthcare",
    "Humana",
    "Kaiser Permanente",
]

SPECIMEN_TYPES = ["Urine", "Blood", "Other"]
SPECIMEN_OTHER_VALUES = ["Saliva", "Stool", "Sputum"]

SPECIALTIES = [
    "Internal Medicine",
    "Family Medicine",
    "General Practice",
    "Endocrinology",
    "Nephrology",
    "Hematology",
]


# ============================================================
# UTILITIES
# ============================================================

def ensure_dirs(base_dir: str):
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    Path(base_dir, PDF_DIR).mkdir(parents=True, exist_ok=True)
    Path(base_dir, IMG_DIR).mkdir(parents=True, exist_ok=True)
    Path(base_dir, LABEL_DIR).mkdir(parents=True, exist_ok=True)


def rand_digits(n: int) -> str:
    return "".join(random.choices(string.digits, k=n))


def rand_alnum(n: int) -> str:
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choices(chars, k=n))


def random_phone() -> str:
    return f"({rand_digits(3)}) {rand_digits(3)}-{rand_digits(4)}"


def random_npi() -> str:
    return rand_digits(10)


def random_patient_id() -> str:
    return rand_alnum(8)


def random_policy_number() -> str:
    return rand_alnum(10)


def random_group_number() -> str:
    return rand_alnum(8)


def random_date_of_birth(min_age=18, max_age=90) -> str:
    today = datetime.today()
    age = random.randint(min_age, max_age)
    dob = today - timedelta(days=365 * age + random.randint(0, 364))
    return dob.strftime("%m/%d/%Y")


def random_recent_date(days_back=365) -> str:
    d = datetime.today() - timedelta(days=random.randint(0, days_back))
    return d.strftime("%m/%d/%Y")


def random_time_12h():
    hour = random.randint(1, 12)
    minute = random.choice([0, 15, 30, 45])
    am_pm = random.choice(["AM", "PM"])
    return f"{hour:02d}:{minute:02d}", am_pm


def choose_tests():
    selected = random.sample(AVAILABLE_TESTS, random.randint(3, 6))
    other = random.choice(OTHER_TESTS) if random.random() < 0.25 else ""
    return selected, other


def choose_font(regular=True):
    if not ENABLE_FONT_VARIATION:
        return "Helvetica" if regular else "Helvetica-Bold"
    return random.choice(FONT_REGULARS if regular else FONT_BOLDS)


def jitter(val, amount=1.5):
    if not ENABLE_TEXT_JITTER:
        return val
    return val + random.uniform(-amount, amount)


# ============================================================
# TEMPLATE FIELD LAYOUT
# ============================================================

# PDF coordinate system for reportlab:
# origin = bottom-left

FIELD_POSITIONS = {
    # Patient information
    "patient_name": (1.45 * inch, 8.72 * inch),
    "dob": (1.55 * inch, 8.28 * inch),
    "patient_id": (1.45 * inch, 7.82 * inch),
    "patient_phone": (1.12 * inch, 7.38 * inch),
    "patient_address": (1.02 * inch, 6.95 * inch),

    # Physician information
    "physician_name": (5.65 * inch, 8.72 * inch),
    "npi": (5.28 * inch, 8.28 * inch),
    "physician_phone": (5.20 * inch, 7.84 * inch),
    "fax": (5.00 * inch, 7.40 * inch),

    # Clinical box start
    "clinical_box": (0.75 * inch, 4.18 * inch, 7.00 * inch, 0.60 * inch),

    # Insurance information
    "insurance_provider": (1.90 * inch, 2.80 * inch),
    "policy_number": (1.32 * inch, 2.38 * inch),
    "group_number": (1.25 * inch, 1.98 * inch),

    # Specimen information
    "collection_date": (5.90 * inch, 2.80 * inch),
    "collection_time": (5.15 * inch, 2.38 * inch),
    "specimen_other_text": (6.92 * inch, 1.38 * inch),

    # Signature / date
    "physician_signature": (1.75 * inch, 0.72 * inch),
    "order_date": (6.05 * inch, 0.72 * inch),

    # Gender text area
    "gender_text": (1.28 * inch, 7.98 * inch),

    # Tests other text
    "tests_other_text": (6.12 * inch, 5.18 * inch),
}

CHECKBOXES = {
    "gender_male": (1.72 * inch, 8.00 * inch),
    "gender_female": (2.52 * inch, 8.00 * inch),

    "CBC": (0.72 * inch, 5.95 * inch),
    "CMP": (2.05 * inch, 5.95 * inch),
    "BMP": (3.18 * inch, 5.95 * inch),

    "Lipid Panel": (0.72 * inch, 5.63 * inch),
    "Electrolyte Panel": (2.05 * inch, 5.63 * inch),

    "Liver Function Tests": (0.72 * inch, 5.31 * inch),
    "Kidney Function Panel": (3.05 * inch, 5.31 * inch),

    "TSH": (0.72 * inch, 4.99 * inch),
    "Hemoglobin A1c": (2.05 * inch, 4.99 * inch),

    "Urinalysis": (0.72 * inch, 4.67 * inch),
    "Iron Studies": (2.05 * inch, 4.67 * inch),

    "PT/INR": (0.72 * inch, 4.35 * inch),
    "PTT": (2.05 * inch, 4.35 * inch),

    "OtherTest": (0.72 * inch, 4.03 * inch),

    "AM": (6.92 * inch, 2.38 * inch),
    "PM": (7.35 * inch, 2.38 * inch),

    "Fasting": (5.12 * inch, 1.78 * inch),
    "Non-Fasting": (6.00 * inch, 1.78 * inch),

    "Urine": (5.12 * inch, 1.38 * inch),
    "Blood": (5.82 * inch, 1.38 * inch),
    "SpecimenOther": (6.58 * inch, 1.38 * inch),
}


# ============================================================
# FAKE RECORD GENERATION
# ============================================================

def generate_fake_record(sample_id: int) -> dict:
    gender = random.choice(["Male", "Female"])
    first_name = fake.first_name_male() if gender == "Male" else fake.first_name_female()
    middle_name = fake.first_name()
    last_name = fake.last_name()
    patient_name = f"{first_name} {middle_name} {last_name}"

    physician_name = f"Dr. {fake.first_name()} {fake.last_name()}"
    tests_requested, tests_other = choose_tests()
    collection_time, am_pm = random_time_12h()
    specimen_type = random.choice(SPECIMEN_TYPES)
    specimen_other_text = random.choice(SPECIMEN_OTHER_VALUES) if specimen_type == "Other" else ""

    return {
        "sample_id": f"{sample_id:05d}",
        "patient_name": patient_name,
        "dob": random_date_of_birth(),
        "gender": gender,
        "patient_id": random_patient_id(),
        "patient_phone": random_phone(),
        "patient_address": fake.address().replace("\n", ", "),
        "physician_name": physician_name,
        "npi": random_npi(),
        "physician_phone": random_phone(),
        "fax": random_phone(),
        "tests_requested": tests_requested,
        "tests_other": tests_other,
        "clinical_info": random.choice(CLINICAL_NOTES),
        "insurance_provider": random.choice(INSURANCE_COMPANIES),
        "policy_number": random_policy_number(),
        "group_number": random_group_number(),
        "collection_date": random_recent_date(),
        "collection_time": collection_time,
        "am_pm": am_pm,
        "fasting": random.choice([True, False]),
        "specimen_type": specimen_type,
        "specimen_other_text": specimen_other_text,
        "physician_signature": physician_name,
        "order_date": random_recent_date(),
        "physician_specialty": random.choice(SPECIALTIES),
    }


# ============================================================
# TEMPLATE PDF CREATION
# ============================================================

def draw_checkbox(c, x, y, size=10):
    c.rect(x, y, size, size, stroke=1, fill=0)


def create_template_pdf(output_pdf_path: str):
    c = canvas.Canvas(output_pdf_path, pagesize=letter)
    width, height = letter

    # Title
    c.setFont("Helvetica-Bold", 22)
    c.drawCentredString(width / 2, 10.35 * inch, "LAB TEST ORDER FORM")
    c.line(0.7 * inch, 10.08 * inch, 7.8 * inch, 10.08 * inch)

    # Top boxes
    c.setLineWidth(1)

    # Patient info box
    c.rect(0.55 * inch, 6.85 * inch, 3.5 * inch, 2.85 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.7 * inch, 9.42 * inch, "PATIENT INFORMATION")
    c.line(0.55 * inch, 9.28 * inch, 4.05 * inch, 9.28 * inch)

    c.setFont("Helvetica", 11)
    c.drawString(0.7 * inch, 8.75 * inch, "Patient Name:")
    c.line(1.45 * inch, 8.72 * inch, 3.85 * inch, 8.72 * inch)

    c.drawString(0.7 * inch, 8.31 * inch, "Date of Birth:")
    c.line(1.55 * inch, 8.28 * inch, 3.0 * inch, 8.28 * inch)

    c.drawString(0.7 * inch, 7.99 * inch, "Gender:")
    draw_checkbox(c, 1.72 * inch, 7.96 * inch, 10)
    c.drawString(1.88 * inch, 7.99 * inch, "Male")
    draw_checkbox(c, 2.52 * inch, 7.96 * inch, 10)
    c.drawString(2.68 * inch, 7.99 * inch, "Female")

    c.drawString(0.7 * inch, 7.85 * inch, "")
    c.drawString(0.7 * inch, 7.85 * inch, "Patient ID:")
    c.line(1.45 * inch, 7.82 * inch, 3.85 * inch, 7.82 * inch)

    c.drawString(0.7 * inch, 7.41 * inch, "Phone:")
    c.line(1.12 * inch, 7.38 * inch, 3.85 * inch, 7.38 * inch)

    c.drawString(0.7 * inch, 6.98 * inch, "Address:")
    c.line(1.02 * inch, 6.95 * inch, 3.85 * inch, 6.95 * inch)

    # Physician box
    c.rect(4.25 * inch, 7.45 * inch, 3.5 * inch, 2.25 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(4.4 * inch, 9.42 * inch, "ORDERING PHYSICIAN")
    c.line(4.25 * inch, 9.28 * inch, 7.75 * inch, 9.28 * inch)

    c.setFont("Helvetica", 11)
    c.drawString(4.4 * inch, 8.75 * inch, "Physician Name:")
    c.line(5.65 * inch, 8.72 * inch, 7.65 * inch, 8.72 * inch)

    c.drawString(4.4 * inch, 8.31 * inch, "NPI #:")
    c.line(5.28 * inch, 8.28 * inch, 7.65 * inch, 8.28 * inch)

    c.drawString(4.4 * inch, 7.87 * inch, "Phone:")
    c.line(5.20 * inch, 7.84 * inch, 7.65 * inch, 7.84 * inch)

    c.drawString(4.4 * inch, 7.43 * inch, "Fax:")
    c.line(5.00 * inch, 7.40 * inch, 7.65 * inch, 7.40 * inch)

    # Tests requested box
    c.rect(0.55 * inch, 3.88 * inch, 7.2 * inch, 2.55 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawCentredString(4.15 * inch, 6.15 * inch, "TESTS REQUESTED")
    c.line(0.55 * inch, 5.98 * inch, 7.75 * inch, 5.98 * inch)

    c.setFont("Helvetica", 10.5)

    # Row 1
    draw_checkbox(c, 0.72 * inch, 5.95 * inch, 10)
    c.drawString(0.90 * inch, 5.98 * inch, "CBC")

    draw_checkbox(c, 2.05 * inch, 5.95 * inch, 10)
    c.drawString(2.23 * inch, 5.98 * inch, "CMP")

    draw_checkbox(c, 3.18 * inch, 5.95 * inch, 10)
    c.drawString(3.36 * inch, 5.98 * inch, "BMP")

    # Row 2
    draw_checkbox(c, 0.72 * inch, 5.63 * inch, 10)
    c.drawString(0.90 * inch, 5.66 * inch, "Lipid Panel")

    draw_checkbox(c, 2.05 * inch, 5.63 * inch, 10)
    c.drawString(2.23 * inch, 5.66 * inch, "Electrolyte Panel")

    # Row 3
    draw_checkbox(c, 0.72 * inch, 5.31 * inch, 10)
    c.drawString(0.90 * inch, 5.34 * inch, "Liver Function Tests")

    draw_checkbox(c, 3.05 * inch, 5.31 * inch, 10)
    c.drawString(3.23 * inch, 5.34 * inch, "Kidney Function Panel")

    # Row 4
    draw_checkbox(c, 0.72 * inch, 4.99 * inch, 10)
    c.drawString(0.90 * inch, 5.02 * inch, "TSH")

    draw_checkbox(c, 2.05 * inch, 4.99 * inch, 10)
    c.drawString(2.23 * inch, 5.02 * inch, "Hemoglobin A1c")

    # Row 5
    draw_checkbox(c, 0.72 * inch, 4.67 * inch, 10)
    c.drawString(0.90 * inch, 4.70 * inch, "Urinalysis")

    draw_checkbox(c, 2.05 * inch, 4.67 * inch, 10)
    c.drawString(2.23 * inch, 4.70 * inch, "Iron Studies")

    # Row 6
    draw_checkbox(c, 0.72 * inch, 4.35 * inch, 10)
    c.drawString(0.90 * inch, 4.38 * inch, "PT/INR")

    draw_checkbox(c, 2.05 * inch, 4.35 * inch, 10)
    c.drawString(2.23 * inch, 4.38 * inch, "PTT")

    # Row 7
    draw_checkbox(c, 0.72 * inch, 4.03 * inch, 10)
    c.drawString(0.90 * inch, 4.06 * inch, "Other:")
    c.line(1.35 * inch, 4.03 * inch, 3.95 * inch, 4.03 * inch)

    # Clinical info box
    c.rect(0.55 * inch, 2.95 * inch, 7.2 * inch, 0.75 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.70 * inch, 3.52 * inch, "CLINICAL INFORMATION / DIAGNOSIS")
    c.line(0.55 * inch, 3.40 * inch, 7.75 * inch, 3.40 * inch)
    c.setFont("Helvetica", 10.5)
    c.line(0.75 * inch, 3.15 * inch, 7.50 * inch, 3.15 * inch)

    # Insurance box
    c.rect(0.55 * inch, 1.45 * inch, 3.5 * inch, 1.10 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.70 * inch, 2.40 * inch, "INSURANCE INFORMATION")
    c.line(0.55 * inch, 2.30 * inch, 4.05 * inch, 2.30 * inch)
    c.setFont("Helvetica", 10.5)
    c.drawString(0.70 * inch, 2.83 * inch, "Insurance Provider:")
    c.line(1.90 * inch, 2.80 * inch, 3.85 * inch, 2.80 * inch)

    c.drawString(0.70 * inch, 2.41 * inch, "Policy #:")
    c.line(1.32 * inch, 2.38 * inch, 3.85 * inch, 2.38 * inch)

    c.drawString(0.70 * inch, 2.01 * inch, "Group #:")
    c.line(1.25 * inch, 1.98 * inch, 3.85 * inch, 1.98 * inch)

    # Specimen box
    c.rect(4.25 * inch, 1.45 * inch, 3.5 * inch, 1.10 * inch)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(4.40 * inch, 2.40 * inch, "SPECIMEN INFORMATION")
    c.line(4.25 * inch, 2.30 * inch, 7.75 * inch, 2.30 * inch)

    c.setFont("Helvetica", 10.5)
    c.drawString(4.40 * inch, 2.83 * inch, "Collection Date:")
    c.line(5.90 * inch, 2.80 * inch, 7.55 * inch, 2.80 * inch)

    c.drawString(4.40 * inch, 2.41 * inch, "Time:")
    c.line(5.15 * inch, 2.38 * inch, 6.55 * inch, 2.38 * inch)
    draw_checkbox(c, 6.92 * inch, 2.35 * inch, 10)
    c.drawString(7.08 * inch, 2.41 * inch, "AM")
    draw_checkbox(c, 7.35 * inch, 2.35 * inch, 10)
    c.drawString(7.51 * inch, 2.41 * inch, "PM")

    draw_checkbox(c, 5.12 * inch, 1.75 * inch, 10)
    c.drawString(5.28 * inch, 1.81 * inch, "Fasting")
    draw_checkbox(c, 6.00 * inch, 1.75 * inch, 10)
    c.drawString(6.16 * inch, 1.81 * inch, "Non-Fasting")

    draw_checkbox(c, 5.12 * inch, 1.35 * inch, 10)
    c.drawString(5.28 * inch, 1.41 * inch, "Urine")
    draw_checkbox(c, 5.82 * inch, 1.35 * inch, 10)
    c.drawString(5.98 * inch, 1.41 * inch, "Blood")
    draw_checkbox(c, 6.58 * inch, 1.35 * inch, 10)
    c.drawString(6.74 * inch, 1.41 * inch, "Other:")
    c.line(6.92 * inch, 1.38 * inch, 7.60 * inch, 1.38 * inch)

    # Signature
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.58 * inch, 0.75 * inch, "PHYSICIAN SIGNATURE:")
    c.line(1.75 * inch, 0.72 * inch, 5.15 * inch, 0.72 * inch)
    c.drawString(5.45 * inch, 0.75 * inch, "DATE:")
    c.line(6.05 * inch, 0.72 * inch, 7.55 * inch, 0.72 * inch)

    c.save()


# ============================================================
# PDF FILLING
# ============================================================

def draw_checkbox_mark(c, x, y, style="x"):
    if style == "x":
        c.setLineWidth(1.2)
        c.line(x + 1, y + 1, x + 9, y + 9)
        c.line(x + 9, y + 1, x + 1, y + 9)
    elif style == "check":
        c.setLineWidth(1.3)
        c.line(x + 1.5, y + 5, x + 4, y + 1.5)
        c.line(x + 4, y + 1.5, x + 9, y + 8.5)
    elif style == "filled":
        c.setFillColor(colors.black)
        c.rect(x + 2, y + 2, 6, 6, stroke=0, fill=1)
        c.setFillColor(colors.black)
    else:
        c.line(x + 1, y + 1, x + 9, y + 9)
        c.line(x + 9, y + 1, x + 1, y + 9)


def get_checkbox_mark_style():
    if not ENABLE_CHECKBOX_VARIATION:
        return "x"
    return random.choice(["x", "check", "filled"])


def overlay_filled_content_on_template(template_pdf_path: str, output_pdf_path: str, record: dict):
    """
    Create a one-page overlay PDF using reportlab, then merge onto template with PyMuPDF.
    """
    packet = io.BytesIO()
    c = canvas.Canvas(packet, pagesize=letter)

    c.setFillColor(colors.black)

    regular_font = choose_font(regular=True)
    bold_font = choose_font(regular=False)

    def draw_text(field_name, value, font_size=10.5, bold=False):
        x, y = FIELD_POSITIONS[field_name]
        c.setFont(bold_font if bold else regular_font, font_size)
        c.drawString(jitter(x, 0.8), jitter(y, 0.8), str(value))

    # Text fields
    draw_text("patient_name", record["patient_name"])
    draw_text("dob", record["dob"])
    draw_text("patient_id", record["patient_id"])
    draw_text("patient_phone", record["patient_phone"])
    draw_text("patient_address", record["patient_address"], font_size=9.5)

    draw_text("physician_name", record["physician_name"])
    draw_text("npi", record["npi"])
    draw_text("physician_phone", record["physician_phone"])
    draw_text("fax", record["fax"])

    draw_text("insurance_provider", record["insurance_provider"])
    draw_text("policy_number", record["policy_number"])
    draw_text("group_number", record["group_number"])

    draw_text("collection_date", record["collection_date"])
    draw_text("collection_time", record["collection_time"])

    if record["specimen_other_text"]:
        draw_text("specimen_other_text", record["specimen_other_text"], font_size=9.5)

    draw_text("physician_signature", record["physician_signature"], font_size=10.0)
    draw_text("order_date", record["order_date"], font_size=10.0)

    # Gender label text near line
    draw_text("gender_text", record["gender"], font_size=10.0)

    if record["tests_other"]:
        draw_text("tests_other_text", record["tests_other"], font_size=9.5)

    # Clinical information
    c.setFont(regular_font, 9.5)
    x, y, w, h = FIELD_POSITIONS["clinical_box"]
    text_obj = c.beginText()
    text_obj.setTextOrigin(jitter(x, 0.8), jitter(y, 0.8))
    text_obj.setLeading(11)
    text_obj.textLines(record["clinical_info"])
    c.drawText(text_obj)

    # Checkboxes
    checkbox_style = get_checkbox_mark_style()

    def mark(box_name):
        x, y = CHECKBOXES[box_name]
        draw_checkbox_mark(c, jitter(x, 0.5), jitter(y, 0.5), style=checkbox_style)

    if record["gender"] == "Male":
        mark("gender_male")
    else:
        mark("gender_female")

    for test in record["tests_requested"]:
        if test in CHECKBOXES:
            mark(test)

    if record["tests_other"]:
        mark("OtherTest")

    mark("AM" if record["am_pm"] == "AM" else "PM")
    mark("Fasting" if record["fasting"] else "Non-Fasting")

    if record["specimen_type"] == "Urine":
        mark("Urine")
    elif record["specimen_type"] == "Blood":
        mark("Blood")
    else:
        mark("SpecimenOther")

    c.save()
    packet.seek(0)

    # Merge overlay with template
    template_doc = fitz.open(template_pdf_path)
    overlay_doc = fitz.open("pdf", packet.read())

    page = template_doc[0]
    page.show_pdf_page(page.rect, overlay_doc, 0)

    template_doc.save(output_pdf_path)
    overlay_doc.close()
    template_doc.close()


# ============================================================
# IMAGE EXPORT + AUGMENTATION
# ============================================================

def render_pdf_to_jpg(pdf_path: str, jpg_path: str, dpi=180):
    """
    Render PDF page to JPG image
    """
    doc = fitz.open(pdf_path)
    page = doc[0]

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=matrix, alpha=False)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    img.save(jpg_path, "JPEG", quality=95)

    doc.close()


def add_image_augmentation(image_path: str):
    if not ENABLE_IMAGE_AUGMENTATION:
        return

    img = Image.open(image_path).convert("RGB")

    # very small rotation
    angle = random.uniform(-1.2, 1.2)
    img = img.rotate(angle, expand=True, fillcolor=(255, 255, 255))

    # slight blur sometimes
    if random.random() < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))

    # light grayscale noise
    arr = np.array(img).astype(np.int16)
    noise = np.random.normal(0, random.uniform(2, 7), arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr)

    # slight resize jitter to simulate scan/camera
    if random.random() < 0.40:
        w, h = img.size
        scale = random.uniform(0.98, 1.02)
        nw, nh = int(w * scale), int(h * scale)
        img = img.resize((nw, nh))
        bg = Image.new("RGB", (w, h), (255, 255, 255))
        paste_x = max((w - nw) // 2, 0)
        paste_y = max((h - nh) // 2, 0)
        bg.paste(img.resize((min(nw, w), min(nh, h))), (paste_x, paste_y))
        img = bg

    img.save(image_path)


# ============================================================
# JSON LABELS
# ============================================================

def write_metadata_jsonl(records, output_path):
    """
    Output format:
    {"text": "{\"field1\": \"value1\", ...}", "file_name": "00001.png"}
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for item in records:
            record = item["record"]
            file_name = item["file_name"]

            text_json_string = json.dumps({
                "patient_name": record["patient_name"],
                "dob": record["dob"],
                "gender": record["gender"],
                "patient_id": record["patient_id"],
                "patient_phone": record["patient_phone"],
                "patient_address": record["patient_address"],
                "physician_name": record["physician_name"],
                "npi": record["npi"],
                "physician_phone": record["physician_phone"],
                "fax": record["fax"],
                "tests_requested": record["tests_requested"],
                "tests_other": record["tests_other"],
                "clinical_info": record["clinical_info"],
                "insurance_provider": record["insurance_provider"],
                "policy_number": record["policy_number"],
                "group_number": record["group_number"],
                "collection_date": record["collection_date"],
                "collection_time": record["collection_time"],
                "am_pm": record["am_pm"],
                "fasting": record["fasting"],
                "specimen_type": record["specimen_type"],
                "specimen_other_text": record["specimen_other_text"],
                "physician_signature": record["physician_signature"],
                "order_date": record["order_date"]
            }, ensure_ascii=False)

            row = {
                "text": text_json_string,
                "file_name": file_name
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_annotation(record: dict) -> dict:
    return {
        "sample_id": record["sample_id"],
        "form_type": "lab_test_order_form",
        "fields": {
            "patient_name": record["patient_name"],
            "dob": record["dob"],
            "gender": record["gender"],
            "patient_id": record["patient_id"],
            "patient_phone": record["patient_phone"],
            "patient_address": record["patient_address"],
            "physician_name": record["physician_name"],
            "npi": record["npi"],
            "physician_phone": record["physician_phone"],
            "fax": record["fax"],
            "tests_requested": record["tests_requested"],
            "tests_other": record["tests_other"],
            "clinical_info": record["clinical_info"],
            "insurance_provider": record["insurance_provider"],
            "policy_number": record["policy_number"],
            "group_number": record["group_number"],
            "collection_date": record["collection_date"],
            "collection_time": record["collection_time"],
            "am_pm": record["am_pm"],
            "fasting": record["fasting"],
            "specimen_type": record["specimen_type"],
            "specimen_other_text": record["specimen_other_text"],
            "physician_signature": record["physician_signature"],
            "order_date": record["order_date"],
        }
    }


def build_donut_gt(record: dict) -> dict:
    """
    Optional Donut-style JSON structure.
    """
    return {
        "gt_parse": {
            "patient_name": record["patient_name"],
            "dob": record["dob"],
            "gender": record["gender"],
            "patient_id": record["patient_id"],
            "patient_phone": record["patient_phone"],
            "patient_address": record["patient_address"],
            "physician_name": record["physician_name"],
            "npi": record["npi"],
            "physician_phone": record["physician_phone"],
            "fax": record["fax"],
            "tests_requested": record["tests_requested"],
            "tests_other": record["tests_other"],
            "clinical_info": record["clinical_info"],
            "insurance_provider": record["insurance_provider"],
            "policy_number": record["policy_number"],
            "group_number": record["group_number"],
            "collection_date": record["collection_date"],
            "collection_time": record["collection_time"],
            "am_pm": record["am_pm"],
            "fasting": str(record["fasting"]).lower(),
            "specimen_type": record["specimen_type"],
            "specimen_other_text": record["specimen_other_text"],
            "physician_signature": record["physician_signature"],
            "order_date": record["order_date"],
        }
    }


# ============================================================
# MAIN PIPELINE
# ============================================================

def generate_dataset():
    ensure_dirs(OUTPUT_DIR)

    template_pdf_path = os.path.join(OUTPUT_DIR, TEMPLATE_PDF_NAME)
    create_template_pdf(template_pdf_path)
    print(f"Template created: {template_pdf_path}")

    manifest = []
    metadata_rows = []

    for i in range(1, NUM_SAMPLES + 1):
        record = generate_fake_record(i)
        sample_id = record["sample_id"]

        pdf_path = os.path.join(OUTPUT_DIR, PDF_DIR, f"{sample_id}.pdf")
        image_file_name = f"{sample_id}.jpg"
        image_path = os.path.join(OUTPUT_DIR, IMG_DIR, image_file_name)
        label_path = os.path.join(OUTPUT_DIR, LABEL_DIR, f"{sample_id}.json")
        donut_label_path = os.path.join(OUTPUT_DIR, LABEL_DIR, f"{sample_id}.donut.json")

        overlay_filled_content_on_template(template_pdf_path, pdf_path, record)
        render_pdf_to_jpg(pdf_path, image_path, dpi=IMAGE_DPI)
        add_image_augmentation(image_path)

        annotation = build_annotation(record)
        with open(label_path, "w", encoding="utf-8") as f:
            json.dump(annotation, f, indent=2, ensure_ascii=False)

        donut_annotation = build_donut_gt(record)
        with open(donut_label_path, "w", encoding="utf-8") as f:
            json.dump(donut_annotation, f, indent=2, ensure_ascii=False)

        manifest.append({
            "sample_id": sample_id,
            "pdf": pdf_path,
            "image": image_path,
            "label_json": label_path,
            "label_donut_json": donut_label_path,
        })

        metadata_rows.append({
            "record": record,
            "file_name": image_file_name
        })

        print(f"Generated sample {sample_id}")

    manifest_path = os.path.join(OUTPUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    metadata_jsonl_path = os.path.join(OUTPUT_DIR, "metadata.jsonl")
    write_metadata_jsonl(metadata_rows, metadata_jsonl_path)

    print("\nDone.")
    print(f"Dataset root: {OUTPUT_DIR}")
    print(f"Manifest: {manifest_path}")
    print(f"Metadata JSONL: {metadata_jsonl_path}")

if __name__ == "__main__":
    generate_dataset()