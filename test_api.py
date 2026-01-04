import requests
import time

url = "http://161.35.225.199:8080/redact"

tests = [
    "Patient John Smith, SSN 123-45-6789",
    "Call me at 555-123-4567 or email john@example.com",
    "DOB: 01/15/1980, MRN: 12345678",
    "Dr. Jane Wilson saw patient at 123 Main St, Boston MA 02101",
    "Medicare ID: 1EG4-TE5-MK72, NPI: 1234567890",
]

print("Testing Chief Resident API\n")

for text in tests:
    start = time.time()
    r = requests.post(url, json={"text": text})
    elapsed = (time.time() - start) * 1000
    
    if r.ok:
        data = r.json()
        print(f"IN:  {text}")
        print(f"OUT: {data['redacted']}")
        print(f"     {data['tokens_found']} tokens, {elapsed:.0f}ms\n")
    else:
        print(f"FAIL: {r.status_code} - {r.text}\n")