from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS 
from secret_key import api_key

#Step 1 :- Document Loader & Text Splitter
# youtube video id
video_id = "LPZh9BOjkQs"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id)

    ## flatten it into plain text
    transcript = " ".join(chunk.text for chunk in transcript_list)
    print(transcript)

except TranscriptsDisabled:
    print("No caption available for this video")


## Step2 divid this transcript it into multiple chunks

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks=splitter.create_documents([transcript])

print(len(chunks))

## Step 3 :- convert this chunks into Embedding Vector  & store it in vector store
embedding = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
vector_store = FAISS.from_documents(chunks,embedding)

## step 4 creating retriever to fetch most similar embedding vector for our query
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})

result = retriever.invoke("what is LLM")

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

question ="is the topic of LLM discussed in this video ? if yes then what was discussed"
retriever_docs = retriever.invoke(question)

### here we are concatinating every page content 
context_text = "\n\n".join(doc.page_content for doc in retriever_docs)

final_prompt = prompt.invoke({"context" : context_text, "question" : question})

# step 6 generate answer
answer = llm.invoke(final_prompt)
print(answer.content)




