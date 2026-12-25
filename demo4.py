from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

report = """Revenue was $4.2 billion, upto 12% year over year. 
Net income was $610 million, compared with $540 million a year ago.
The company opened 14 new stores and closed 2. 
For Q4, management expects revenue of $4.4 to $4.6 billion."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=0
)
chunks = splitter.split_text(report)
store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(model="gemini-embedding-2"))
store.add_texts(chunks)

question = "What does management expect next quarter?"
docs = store.similarity_search(question, k=2)
context = "\n".join(doc.page_content for doc in docs)

prompt = ChatPromptTemplate.from_template(
    """Answer using ONLY the context.
If the answer is not there, say "Not in the report"
CONTEXT: 
{context}
    
QUESTION: {question}"""
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
chain = prompt | llm | StrOutputParser()

print(len(chunks), "chunks")
print(chain.invoke({"context": context, "question":question}))
