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

question = embed("How much profit did the company make?")
a = embed("Net income was $610 million.")
b = embed("The comapny opened 14 new stores. ")

print("Numbers per embedding: ", len(question))
print("question vs net income: ", question @ a)
print("question vs net stores: ", question @ b)

