from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()


report = """Acme Corp Q3 FY26: Revenue was $4.2 billion, upto 12% year over year.
Net income was $610 million. The company opened 14 new stores
"""

prompt = f"""Summarise this earning report in 3 bullet points.
Use only facts from the report.

REPORT: 
{report}"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
)
print(response.text)