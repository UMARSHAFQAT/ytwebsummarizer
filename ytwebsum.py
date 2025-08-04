import streamlit as st
import validators
import requests
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain

# --- Streamlit UI ---
st.set_page_config(page_title="YT/Web Summarizer", page_icon="🧠")
st.title("📽️ YouTube & 🌐 Website Text Summarizer")

# --- API Key Input ---
groq_api_key = st.text_input("🔑 Enter your Groq API Key", type="password")

# --- Input Selection ---
source_type = st.radio("Select Content Source:", ["YouTube URL", "Website URL"])
url_input = st.text_input("Paste the URL here")
summarize_button = st.button("Summarize", key="summarize_btn")

# --- Document Loader ---
from urllib.parse import urlparse, parse_qs
from pytube import YouTube
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.docstore.document import Document

def extract_video_id(url: str) -> str:
    """Extract video ID from YouTube URL."""
    try:
        # Handle various YouTube URL formats
        if "youtube.com/watch" in url:
            parsed_url = urlparse(url)
            query_params = parse_qs(parsed_url.query)
            if 'v' in query_params:
                return query_params['v'][0]
        elif "youtu.be/" in url:
            return url.split("youtu.be/")[1].split("?")[0].split("/")[0]
        elif "youtube.com/embed/" in url:
            return url.split("embed/")[1].split("?")[0].split("/")[0]
        elif "youtube.com/v/" in url:
            return url.split("v/")[1].split("?")[0].split("/")[0]
        elif "youtube.com/shorts/" in url:
            return url.split("shorts/")[1].split("?")[0].split("/")[0]
        
        # If no video ID found, try to extract from the last part of the URL
        path_parts = urlparse(url).path.split("/")
        for part in path_parts:
            if part and len(part) == 11:  # YouTube video IDs are typically 11 characters
                return part
                
        raise ValueError("No valid video ID found in URL")
    except Exception:
        raise ValueError("Could not extract YouTube video ID. Please provide a valid YouTube URL.")

def fetch_youtube_transcript(video_id: str) -> str:
    """Fetch YouTube transcript with fallback options."""
    try:
        # First try to get video info
        try:
            yt = YouTube(f"https://youtube.com/watch?v={video_id}")
            video_url = f"https://youtube.com/watch?v={video_id}"
            title = yt.title
            description = yt.description
        except Exception as e:
            st.warning("⚠️ Could not fetch video metadata, but will try to get transcript...")
            title = "Video Title Unavailable"
            description = "Description Unavailable"
        
        try:
            # Try to get transcript
            try:
                # First try with default language
                transcript = YouTubeTranscriptApi.get_transcript(video_id)
            except:
                # Try with language selection
                transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
                # Try English first
                try:
                    transcript = transcript_list.find_generated_transcript(['en']).fetch()
                except:
                    try:
                        # Try auto-generated English
                        transcript = transcript_list.find_generated_transcript(['en-US']).fetch()
                    except:
                        # Get any available transcript
                        available_transcripts = transcript_list.manual_transcripts
                        if available_transcripts:
                            first_transcript = list(available_transcripts.values())[0]
                            transcript = first_transcript.fetch()
                        else:
                            raise Exception("No transcripts available for this video")
            
            # Combine transcript pieces into a single text
            full_transcript = ' '.join([piece['text'] for piece in transcript])
            
            # Create the full content with available info
            video_info = f"Title: {title}\nDescription: {description}\n\nTranscript:\n{full_transcript}"
            return video_info
            
        except Exception as e:
            # If no transcript is available, try to get just the video description
            if description and description.strip():
                return f"Title: {title}\n\nDescription: {description}\n\n[No transcript available for this video, summarizing from description only]"
            raise Exception(f"No transcript or meaningful description available: {str(e)}")
        
    except Exception as e:
        raise Exception(f"Failed to process YouTube video: {str(e)}")

def fetch_documents(url, source):
    try:
        if source == "Website URL":
            # Add headers to mimic a browser request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            # First check if the website is accessible
            try:
                response = requests.get(url, timeout=10, headers=headers, verify=True)
                response.raise_for_status()
            except requests.exceptions.Timeout:
                raise Exception("Website request timed out. Please try again.")
            except requests.exceptions.SSLError:
                # Try without SSL verification if SSL fails
                try:
                    response = requests.get(url, timeout=10, headers=headers, verify=False)
                    response.raise_for_status()
                except Exception:
                    raise Exception("Failed to access the website securely.")
            except requests.exceptions.RequestException as e:
                raise Exception(f"Failed to access website: {str(e)}")
            
            try:
                # Use BeautifulSoup as a fallback if UnstructuredURLLoader fails
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                # Get text and clean it up
                text = soup.get_text(separator='\n', strip=True)
                
                # Create document
                documents = [Document(page_content=text)]
                
                if not text.strip():
                    # Try UnstructuredURLLoader as fallback
                    loader = UnstructuredURLLoader(urls=[url], headers=headers)
                    documents = loader.load()
                
            except Exception as e:
                raise Exception(f"Failed to parse website content: {str(e)}")
            
        else:  # YouTube URL
            try:
                video_id = extract_video_id(url)
                content = fetch_youtube_transcript(video_id)
                documents = [Document(page_content=content)]
            except ValueError as e:
                raise Exception(f"Invalid YouTube URL: {str(e)}")
            except Exception as e:
                raise Exception(f"Failed to load YouTube content: {str(e)}")
        
        if not documents or not documents[0].page_content.strip():
            raise Exception("No readable content found in the provided URL.")
        
        return documents

    except Exception as e:
        st.error(f"⚠️ Failed to load content: {e}")
        return None

# --- Main Logic ---
if summarize_button:
    if not groq_api_key:
        st.error("❌ Please enter a valid Groq API Key.")
    elif not validators.url(url_input):
        st.error("❌ Invalid URL provided.")
    else:
        with st.spinner("⏳ Processing..."):
            docs = fetch_documents(url_input, source_type)

            if not docs:
                st.error("❌ Unable to extract content.")
            else:
                try:
                    word_count = sum(len(doc.page_content.split()) for doc in docs)
                    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama3-8b-8192")

                    if word_count < 1500:
                        st.info(f"📄 Using STUFF summarization ({word_count} words)")
                        chain = load_summarize_chain(llm, chain_type="stuff")
                    else:
                        st.info(f"📄 Using MAP-REDUCE summarization ({word_count} words)")
                        chain = load_summarize_chain(llm, chain_type="map_reduce")

                    result = chain.invoke(docs)
                    st.success("✅ Summary:")
                    st.write(result['output_text'])

                    st.download_button(
                        "💾 Download Summary", 
                        result['output_text'], 
                        file_name="summary.txt",
                        key="download_btn"
                    )

                except Exception as e:
                    st.error(f"❌ Summarization failed: {e}")