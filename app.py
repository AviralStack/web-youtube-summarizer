import os
import re

from dotenv import load_dotenv
load_dotenv()

import validators
import streamlit as st

from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq
from langchain_community.document_loaders import UnstructuredURLLoader



if "LANGCHAIN_API_KEY" in st.secrets:
    os.environ["LANGCHAIN_API_KEY"] = st.secrets["LANGCHAIN_API_KEY"]

if "LANGCHAIN_PROJECT" in st.secrets:
    os.environ["LANGCHAIN_PROJECT"] = st.secrets["LANGCHAIN_PROJECT"]

os.environ["LANGCHAIN_TRACING_V2"] = "true"



st.set_page_config(page_title="YouTube & Website Summarizer")

st.title("📄 LangChain URL / YouTube Summarizer")
st.subheader("Summarize any YouTube video or Website")

with st.sidebar:
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password"
    )

generic_url = st.text_input(
    "Enter YouTube or Website URL"
)


if st.button("Summarize"):

    if not groq_api_key.strip():
        st.error("Please enter your Groq API Key")
        st.stop()

    if not generic_url.strip():
        st.error("Please enter a URL")
        st.stop()

    if not validators.url(generic_url):
        st.error("Please enter a valid URL")
        st.stop()

    try:



            if "youtube.com" in generic_url or "youtu.be" in generic_url:

                video_id = re.search(
                    r"(?:v=|\/)([0-9A-Za-z_-]{11})",
                    generic_url
                ).group(1)

                transcript = None

                # Try English first
                try:
                    transcript = YouTubeTranscriptApi().fetch(
                        video_id,
                        languages=["en"]
                    )
                except Exception:
                    pass

                if transcript is None:
                    try:
                        transcript = YouTubeTranscriptApi().fetch(
                            video_id,
                            languages=["hi"]
                        )
                    except Exception:
                        pass

                if transcript is None:
                    for lang in ["en-US", "en-GB"]:
                        try:
                            transcript = YouTubeTranscriptApi().fetch(
                                video_id,
                                languages=[lang]
                            )
                            break
                        except Exception:
                            pass


                if transcript is None:

                    try:
                        transcript_list = YouTubeTranscriptApi.list_transcripts(
                            video_id
                        )

                        transcript_obj = next(iter(transcript_list))
                        transcript = transcript_obj.fetch()

                    except Exception:
                        st.error(
                            "No transcript available for this video."
                        )
                        st.stop()

                transcript_text = " ".join(
                    item.text if hasattr(item, "text") else item["text"]
                    for item in transcript
                )

                docs = [
                    Document(page_content=transcript_text)
                ]


            else:

                loader = UnstructuredURLLoader(
                    urls=[generic_url],
                    ssl_verify=False,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/137.0.0.0 Safari/537.36"
                        )
                    }
                )

                docs = loader.load()



            text = "\n\n".join(
                doc.page_content
                for doc in docs
            )


            splitter = RecursiveCharacterTextSplitter(
                chunk_size=3000,
                chunk_overlap=300
            )

            chunks = splitter.split_text(text)


            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model="openai/gpt-oss-120b",
            )

            parser = StrOutputParser()


            chunk_prompt = PromptTemplate.from_template(
                """
                Summarize the following content.

                Focus on:
                - Main ideas
                - Important details
                - Key takeaways

                Content:
                {text}
                """
            )

            chunk_chain = (
                chunk_prompt
                | llm
                | parser
            )


            chunk_summaries = []

            progress = st.progress(0)

            total_chunks = len(chunks)

            for i, chunk in enumerate(chunks):

                summary = chunk_chain.invoke(
                    {"text": chunk}
                )

                chunk_summaries.append(summary)

                progress.progress(
                    (i + 1) / total_chunks
                )

            combined_summary = "\n\n".join(
                chunk_summaries
            )



            final_prompt = PromptTemplate.from_template(
                """
                Create a comprehensive summary in approximately 300 words.

                Include:
                - Main topic
                - Key concepts
                - Important insights
                - Actionable takeaways
                - Final conclusion

                Summaries:
                {text}
                """
            )

            final_chain = (
                final_prompt
                | llm
                | parser
            )

            final_summary = final_chain.invoke(
                {"text": combined_summary}
            )

            st.success("Summary Generated Successfully!")

            st.markdown("## Final Summary")
            st.write(final_summary)

    except Exception as e:
        st.exception(e)