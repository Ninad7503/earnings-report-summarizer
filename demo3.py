import numpy as np
from dotenv import load_dotenv
from google import genai 

load_dotenv()
client = genai.Client()

def embed(text):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
    )
    return np.array(result.embeddings[0].values)

chunks = [
    "Revenue was $4.2 billion, up 12% year over year.",
    "Net income was $610 million, compared with $540 million a year ago.",
    "The comapny opened 14 new stores and closed 2.",
    "For Q4, management expects revenue of $4.4 to $4.6 billion.",
]

index = [(chunk, embed(chunk)) for chunk in chunks]

question = "Who is the CEO?"
q = embed(question)
ranked = sorted(index, key=lambda item: q @ item[1], reverse=True)
context = "\n".join(chunk for chunk, _ in ranked[:1])

prompt = f"""Answer using ONLY the context. 
If the answer is not there, say "Not in the report."

CONTEXT: 
{context}

QUESTION: {question}
"""

answer = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)
print("RETREIVED:\n" + context)
print("\nANSWER:\n" + answer.text)

