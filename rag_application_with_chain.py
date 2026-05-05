from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from secret_key import api_key

video_id = "LPZh9BOjkQs"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id)

    transcript = " ".join(chunk.text for chunk in transcript_list)

except TranscriptsDisabled:
    print("No caption available for this video")
    exit()


## Step2 divid this transcript it into multiple chunks

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks=splitter.create_documents([transcript])

print(len(chunks))

## Step 3 :- convert this chunks into Embedding Vector  & store it in vector store
embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
vector_store = FAISS.from_documents(chunks,embedding)

## step 4 creating retriever to fetch most similar embedding vector for our query
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})

# step 5 Augementation creating one prompt with help of this result & query 
llm = ChatOpenAI(model="gpt-4o-mini",api_key=api_key,temperature=0.2)

prompt = PromptTemplate(
    template = """
you are a helpful assistant.
Answer only from the provided context.
if context was insufficient, just say you dont know.
  {context}
  Question : {question}
""",
input_variables=['context','question']
)

# -----------------------------
# Step 6: Format Documents (FIXED)
# -----------------------------
def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


parallel_chain = RunnableParallel({
     'context' : retriever | RunnableLambda(format_docs),
     'question' : RunnablePassthrough()
 })

parallel_chain.invoke('what is LLM')

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

query1 = "What is LLM?"
query2 = "Is the topic of LLM discussed in this video? If yes, what was discussed?"
query3 = "Can you summarize the video?"

print("\n--- Answer 1 ---")
print(main_chain.invoke(query1))

print("\n--- Answer 2 ---")
print(main_chain.invoke(query2))

print("\n--- Answer 3 ---")
print(main_chain.invoke(query3))





