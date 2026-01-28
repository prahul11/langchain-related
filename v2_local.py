# @title QnA Script
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
from langchain.chains import LLMChain
# from langchain.chains.combine_documents import ReduceDocumentsChain, MapReduceDocumentsChain
from langchain_google_genai import ChatGoogleGenerativeAI  # or OpenAI
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings
# import google.generativeai as genai
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
from time import sleep
# import logging
# logging.getLogger("langchain_google_genai").setLevel(logging.CRITICAL)
# logging.getLogger("google.generativeai").setLevel(logging.CRITICAL)
# logging.getLogger("langchain").setLevel(logging.CRITICAL)
from dotenv import load_dotenv
import os
import pandas as pd
# from langchain.output_parsers import JSONOutputParser
# from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import JsonOutputParser

from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import re
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
import hashlib
import sqlite3
import csv
import datetime
import csv
import json
import os
from typing import Union, List, Dict, Any
from time import sleep
# -----------------------------------------------
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
# from langchain.output_parsers import JsonOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# -----------------------------------------------------
# CONFIG
# -----------------------------------------------------
# os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"

# EMBED_MODEL = "models/text-embedding-004"
# LLM_MODEL = "gemini-1.5-flash"


load_dotenv()  # loads .env from current directory

API_KEY = os.getenv("API_KEY")
API_KEY = API_KEY.strip()
MODEL_NAME = "gemma3:1b"   # or gemma3:4b if RAM allows
embedding_model_name = "nomic-embed-text"  # best local embedding with Ollama

parser = JsonOutputParser()
per_question_sleep = 60


def split_text(text, cs=10000, co=2500):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cs,      # works well for map-stage
        chunk_overlap=co
    )
    return splitter.split_text(text)


def url_to_hash(url):
    # url = url.replace('ix?doc=/','')
    # encoded_url = url.encode('utf-8')
    # hash_object = hashlib.sha256(encoded_url)
    # hex_digest = hash_object.hexdigest()
    return hashlib.sha1(url.encode()).hexdigest()

    # return hex_digest

def ensure_edgar_table(db_path='edgar.db'):
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute('''
            CREATE TABLE IF NOT EXISTS edgar_data (
                url TEXT,
                url_hash TEXT ,
                url_data TEXT
            )
        ''')
        conn.commit()    
    finally:
        conn.close()


def get_edgara_data(url):
    url = url.replace('ix?doc=/','')
    headers = {
        "User-Agent": "Snowball Research rahul@snowballresearch.com",
        "Accept-Encoding": "gzip, deflate",
        "Host": "www.sec.gov"
    }
    try:
        r = requests.get(url, headers=headers, timeout=50)
        html = r.text
        # soup = BeautifulSoup(html, "lxml")
        # text = soup.get_text(" ", strip=True)
        text = optimize_html_for_llm(html)
        return text
    except Exception as e:
        print(str(e))
        return None


def optimize_html_for_llm(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for bad in soup(["script", "style", "noscript"]):
        bad.decompose()
    allowed = {
        "p", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li",
        "table", "thead", "tbody", "tr", "th", "td",
        "b", "strong", "i", "em", "u", "br",
        "pre", "code",
    }
    for tag in soup.find_all():
        tag.attrs = {}  # remove attributes
        if tag.name not in allowed:
            tag.unwrap()  # remove tag but keep its text
    cleaned = soup.decode()
    cleaned = re.sub(r">\s+<", "><", cleaned)   # collapse spaces between tags
    cleaned = re.sub(r"\s+", " ", cleaned)      # collapse internal spaces
    cleaned = cleaned.strip()
    return cleaned


def save_edgar_data(url, text, db_path='edgar.db'):
    if text is None:
        print("No text to save.")
        return    
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        url_hash = url_to_hash(url)
        cur.execute('''
            INSERT INTO edgar_data (url, url_hash, url_data)
            VALUES (?, ?, ?)
        ''', (url, url_hash, text))
        conn.commit()
    finally:
        conn.close()


def check_edgar_data_present_and_return(url, db_path='edgar.db'):
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        url_hash = url_to_hash(url)
        cur.execute('''
            SELECT url_data FROM edgar_data WHERE url_hash=?
        ''', (url_hash,))
        row = cur.fetchone()
        if row:
            return row[0]
        else:
            return None
    finally:
        conn.close()



# -----------------------------------------------------
# FUNCTIONS
# -----------------------------------------------------

def load_or_create_collection(collection_name: str, raw_text: str = None):
    """
    If collection exists → load Chroma  
    If not exists → create new collection, chunk text, embed, store
    """
    embeddings = OllamaEmbeddings(
        model=embedding_model_name
    )
    persist_dir = f"./chroma_store/{collection_name}"

    try:
        db = Chroma(
            collection_name=collection_name,
            persist_directory=persist_dir,
            embedding_function=embeddings
        )
        if len(db.get()["ids"]) > 0:
            print("🔹 Existing collection loaded:", collection_name)
            return db, False
    except Exception as e:
        print("Error loading collection:", str(e))
        print("No existing collection found:", collection_name)
        return None, False

    # If new collection and no text provided
    if not raw_text:
        print("⚠️ Collection not found and no text provided. Returning empty DB.")
        return None, False

    print("🆕 Creating new collection:", collection_name)

    # Chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=6000, chunk_overlap=2500)
    chunks = splitter.split_text(raw_text)
    db = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )
    db.persist()
    return db, True


# def ask_question_from_rag(db, query: str, modelName=MODEL_NAME):
#     """Query vector DB → pass retrieved docs to Gemini → get answer."""
#     llm = ChatGoogleGenerativeAI(model=modelName, google_api_key=API_KEY)
#     docs = db.similarity_search(query, k=3)
#     content = "\n\n".join([d.page_content for d in docs])
#     prompt = f"{content}\n\nQuestion: {query} \n\n Answer strictly based on the above content."
#     resp = llm.invoke(prompt)
#     return resp.content


def ask_question_from_rag(db, query: str, modelName=MODEL_NAME):
    """Query vector DB → send docs + question to Gemini → return JSON dict."""
    
    llm = Ollama(
        model=modelName,
        temperature=0
    )    
    docs = db.similarity_search(query, k=3)
    content = "\n\n".join([d.page_content for d in docs])
    prompt = PromptTemplate(
        template="""
Using ONLY the content below, answer the question.
Output MUST be a valid dictionary or list of dictionary.
if user is asking for table then provide only list of dictionary.
{format_instructions}

Content:
{context}

Question:
{query}
""",
        input_variables=["context", "query"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    chain = prompt | llm | parser
    print(query)
    result = chain.invoke({"context": content, "query": query})
    return result   # <-- returns Python dict (dynamic keys)
    

# def ask_gemini(question, modelName=MODEL_NAME):
#     try:
#         llm = ChatGoogleGenerativeAI(                
#                 model= modelName,
#                 google_api_key=API_KEY)
#         response = llm.invoke(question)
#         return response.content
#     except Exception as e:
#         print("Error in Gemini API call:", str(e))
#         return "Error in Gemini API call."


def ask_gemini(question, modelName=MODEL_NAME):
    """Ask Gemini → get dynamic JSON dict."""
    try:
        # llm = ChatGoogleGenerativeAI(model=modelName, google_api_key=API_KEY)
        llm  = Ollama(
        model=modelName,
        temperature=0
    )
        prompt = PromptTemplate(
            template="""
Answer the question in a valid dictionary or list of dictiionary.
Keys & structure must be chosen dynamically based on the question.
if user is asking for table then provide only list of dictionary

{format_instructions}

Question:
{query}
""",
            input_variables=["query"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        chain = prompt | llm | parser
        result = chain.invoke({"query": question})

        return result   # <-- returns dict

    except Exception as e:
        print("Error in Gemini API call:", str(e))
        return {"error": str(e)}

def route_question(question, modelName=MODEL_NAME):
    router_llm = Ollama(
        model=modelName,
        temperature=0
    )
    router_prompt = f""" there is a some document related to edgar fillings . And a question related to those document.
    The document will be shared in the next question.
    First read the question carefully and decide whether you need - some part of the document or whole document to answer this question correctly.
    give answer - "rag" if part of the document is required or "text" for wwhole document. 
    . Question: {question}
"""
    resp = router_llm.invoke(router_prompt).content.lower()
    if "rag" in resp:
        return "rag"
    return "direct"

def generic_question():
    llm = Ollama(
        model=MODEL_NAME,
        temperature=0
    )
    chat = llm.invoke("Hi , who are you")
    return chat


def split_text_n_run_llm(text, question, modelName=MODEL_NAME):
    chunks = split_text(text)
    llm = Ollama(
        model=modelName,
        temperature=0
    )
    answers = []
    for chunk in chunks:
        sleep(2)
        prompt = f"""You are an expert financial analyst . Read the below information and answer carefully, avoid unnecessary information while replying
        -{chunk}\n\nQuestion: {question}\n\nAnswer based on the above information."""
        resp = llm.invoke(prompt)
        answers.append(resp.content)
    combined_answer = "\n\n".join(answers)
    prompt_final = f"""
        Given the following partial answers to the question, 
        provide a concise final answer. {combined_answer} \n\nQuestion: {question}"""
    resp_final = llm.invoke(prompt_final)
    return resp_final.content


META_KEYS = ["url", "answered_through", "model_name", "question_no", "question"]

def _normalize_value(v: Any) -> Any:
    """Convert nested structures to JSON string, leave primitives as-is."""
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v

# def append_table_block_to_csv(
#     llm_data: Union[Dict[str, Any], List[Dict[str, Any]]],
#     url: str,
#     r_o_l: str,
#     model_name: str,
#     question_no: int,
#     question: str,
#     filename: str = "LLM_answers.csv"
# ):
#     """
#     Append a 'table block' to CSV:
#       - header row (meta + dynamic keys)
#       - one or more data rows (llm_data can be a dict or list of dicts)
#       - a blank row separating tables

#     Example:
#       append_table_block_to_csv({"name":"Kohli","runs":13000}, ...)
#       append_table_block_to_csv([{"a":1},{"a":2}], ...)
#     """

#     if isinstance(llm_data, dict):
#         rows = [llm_data]
#     elif isinstance(llm_data, list):
#         rows = llm_data
#     else:
#         raise ValueError("llm_data must be a dict or list of dicts")

#     # prepare merged field order: meta first, then dynamic keys in insertion order
#     # collect dynamic keys from all rows to ensure header includes any key present in the block
#     dynamic_keys = []
#     for r in rows:
#         for k in r.keys():
#             if k not in dynamic_keys:
#                 dynamic_keys.append(k)

#     header = META_KEYS + dynamic_keys

#     # prepare rows as lists following the header order
#     prepared_rows = []
#     for r in rows:
#         row_map = {
#             "url": url,
#             "answered_through": r_o_l,
#             "model_name": model_name,
#             "question_no": question_no,
#             "question": question
#         }
#         # add dynamic keys (if key missing in a particular row, keep empty)
#         for k in dynamic_keys:
#             value = r.get(k)
#             row_map[k] = _normalize_value(value) if value is not None else ""
#         # create list in header order
#         prepared_rows.append([row_map.get(col, "") for col in header])

#     # Append header + rows + blank line to file
#     file_exists = os.path.isfile(filename)

#     # Use newline="" to avoid extra blank lines on Windows
#     with open(filename, "a", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)

#         # Always write header for each table block (so different tables can have different headers)
#         writer.writerow(header)

#         # write all rows for this block
#         for prow in prepared_rows:
#             writer.writerow(prow)

#         # blank row as separator
#         writer.writerow([])


def append_table_block_to_csv(
    answer_json,
    url,
    answered_through,
    model_name,
    question_no,
    question,
    filename="LLM_answers.csv"
):

    import csv, json, os

    # Normalize to list
    if not isinstance(answer_json, list):
        answer_json = [answer_json]

    # Collect dynamic keys
    dynamic_keys = []
    for row in answer_json:
        for k in row.keys():
            if k not in dynamic_keys:
                dynamic_keys.append(k)

    META_KEYS = ["url", "answered_through", "model_name", "question_no", "question"]
    header = META_KEYS + dynamic_keys

    def clean_text(t):
        return " ".join(str(t).split())

    # Write block (header + rows + blank line)
    with open(filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # ALWAYS write header for every table block
        writer.writerow(header)

        # Write rows
        for row in answer_json:
            row_out = [
                url,
                answered_through,
                model_name,
                question_no,
                clean_text(question)
            ]
            for key in dynamic_keys:
                val = row.get(key, "")
                if isinstance(val, (dict, list)):
                    val = json.dumps(val, ensure_ascii=False)
                row_out.append(val)
            writer.writerow(row_out)

        # Add blank line
        writer.writerow([])

def main():
    ensure_edgar_table() 
    while True:
        print("\nChoose an option:")
        print("1 - Gemini decision - RAG vs Complete document")
        print("2 - RAG (Fact-based question)")
        print("3 - Complete text processing")
        print("0 - Exit")
        choice = input("Enter your choice: ").strip()
        q_df = pd.read_excel("questions.xlsx")
        questions = q_df["questions"].dropna().tolist()
        u_df = pd.read_excel("urls.xlsx")
        urls_list = u_df["urls"].dropna().tolist()
        for url in urls_list:
            url= url.replace('ix?doc=/','')
            data = check_edgar_data_present_and_return(url)
            if data is None:
                print("data not present, fetching from sec.gov")
                data = get_edgara_data(url)
                save_edgar_data(url, data)
            # print(data[:500])  # Print first 500 characters of the data
            if data:
                # print(len(data))
                collection_name = url_to_hash(url)
                db, created = load_or_create_collection(
                    collection_name=collection_name,
                    raw_text=data
                )
                print(f"Collection created: {created}")
                print(f"Collection name: {collection_name}")
                print(f"Number of documents in collection: {len(db.get()['ids'])}")
                for iq, ques in enumerate(questions):
                    sleep(per_question_sleep)
                    answer = None
                    r_o_l = None
                    if choice == "1":
                        route = route_question(ques)
                        print(f"Routing question: '{ques}' via '{route}'")
                        if "rag" in route.lower():
                            answer = ask_question_from_rag(db, ques)
                            r_o_l = "RAG"
                        else:
                            prompt = f"""read the text content carefully and answer the question strictly based on this
                            \ntext data -{data} - \nQuestion {ques}"""
                            answer = ask_gemini(question=prompt, modelName=MODEL_NAME)
                            r_o_l = "LLM"
                        print("\nQUESTION:", ques)
                        print("ANSWER:", answer)
                        
                    elif choice == "2":
                        answer = ask_question_from_rag(db, ques)
                        r_o_l = "RAG"
                    elif choice == "3":
                        prompt = f"""read the text content carefully and answer the question strictly based on this
                        \ntext data -{data} - \nQuestion {ques}"""
                        answer = ask_gemini(question=prompt, modelName=MODEL_NAME)
                        r_o_l = "LLM"
                    elif  choice == "0":
                        print("Exiting...")
                        break
                    else:
                        print("Invalid choice, please try again.")
                    if answer :
                        print(answer)
                        # input()
                        # with open("LLM_answers.txt", "a", encoding="utf-8") as f:
                        #     f.write(url + "\n")
                        #     f.write("\n")
                        #     f.write("Answered through "+ r_o_l + " Using model: " + MODEL_NAME + "\n" )
                        #     f.write("Q. " + str(iq+1) + " "+ ques + "\n")
                        #     f.write(answer + "\n")
                        #     f.write("-"*100 )
                        append_table_block_to_csv(
                        answer,
                        url,
                        r_o_l,
                        MODEL_NAME,
                        iq +1,
                        ques,
                        "Gemini_answers.csv"
                    )
                        

def general_rag_question(url, question):
    ensure_edgar_table()
    data = check_edgar_data_present_and_return(url)
    if data is None:
        print("data not present, fetching from sec.gov")
        data = get_edgara_data(url)
        save_edgar_data(url, data)
    if data:
        collection_name = url_to_hash(url)
        db, created = load_or_create_collection(
            collection_name=collection_name,
            raw_text=data
        )
        print(f"Collection created: {created}")
        print(f"Collection name: {collection_name}")
        # print(f"Number of documents in collection: {len(db.get()['ids'])}")
        answer = ask_question_from_rag(db, question)
        return answer
    return "No data found."

if __name__ == '__main__':
    # l = general_rag_question("https://www.sec.gov/Archives/edgar/data/1660134/000166013425000138/okta-20250811.htm",
                            #  "tell me somethiong amazing for this document")
    # "What is the name of the company and do you see any new appointment, if yes mention name and designation, else say no?")
    # print(l)
    print(ask_gemini("Who is the president of the United States of America?", modelName=MODEL_NAME))