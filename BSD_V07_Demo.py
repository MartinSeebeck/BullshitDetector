"""
Logic of the approach:

User input
   ↓
Detect demo shortcut or URL
   ↓
Fetch article text
   ↓
try LLM with web search
if success → use structured object
if failure → show error
   ↓
Pydantic validation (ResponseModel)
   ↓
Typed Python object
   ↓
UI rendering


TO DO:
Embed user prompt printouts
Web search playground

"""

import os
import json
import streamlit as st
import requests
from enum import Enum
from pydantic import BaseModel
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from openai import OpenAI
from urllib.parse import urlparse


# ----------------------------
# Load API key
# ----------------------------

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ----------------------------
# Load embedding model
# ----------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ----------------------------
# Demo articles
# ----------------------------

DEFAULT_NEWS_ITEMS_LISTING = [
    "https://www.rmg.co.uk/stories/space-astronomy/moon-landing-conspiracy-theories-debunked",
    "https://www.breitbart.com/economy/2026/04/22/report-gov-newsom-spent-1-billion-to-import-400000-extra-illegal-migrants/",
    "https://www.theguardian.com/commentisfree/2026/apr/12/united-states-trump-destruction"
]

# WEIGHTS AND SOURCES

DEFAULT_SOURCE_WEIGHT = 0.5
LOW_QUALITY_WEIGHT = 0.2

TRUSTED_SOURCES = {
    "reuters.com": 1.0,
    "apnews.com": 1.0,
    "bbc.com": 0.9,
    "nzz.ch": 1.0,
    "tagesschau.de": 0.7,
    "pbs.org": 0.8,
}

VERDICT_WEIGHTS = {
    "supported": 1.0,
    "partially_supported": 0.7,
    "unverifiable": 0.4,
    "contradicted": 0.1
}


# ----------------------------
# Article extraction
# ----------------------------

def extract_article_text(url):
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs)
        if len(text) < 200:
            return None
        return text[:4000]
    except:
        return None


# ----------------------------
# Input routing
# ----------------------------

def get_articles(user_input):
    if user_input.lower() == "demo":
        results = []
        for url in DEFAULT_NEWS_ITEMS_LISTING:
            text = extract_article_text(url)
            if text:
                results.append((url, text))
        return results
    else:
        text = extract_article_text(user_input)
        if text:
            return [(user_input, text)]
    return None


# ----------------------------
# LLM credibility scoring
# ----------------------------

# CLASSES
class Source(BaseModel):
    url: str
    domain: str | None = None

class OverallAssessment(BaseModel):
    summary: str
    credibility_score: float
    key_strengths: list[str]
    key_concerns: list[str]

class VerdictEnum(str, Enum):
    supported = "supported"
    partially_supported = "partially_supported"
    contradicted = "contradicted"
    unverifiable = "unverifiable"

class Claim(BaseModel):
    claim_text: str
    verdict: VerdictEnum
    evidence_summary: str
    sources: list[Source] = []

class ResponseModel(BaseModel):
    main_claims:list[Claim]
    overall_assessment: OverallAssessment


# FUNCTIONS

def get_domain(url):
    try:
        return urlparse(url).netloc.replace("www.", "")
    except:
        return "unknown"


def get_source_weight(domain):
    if not domain:
        return DEFAULT_SOURCE_WEIGHT
    for trusted in TRUSTED_SOURCES:
        if trusted in domain:
            return TRUSTED_SOURCES[trusted]
    if "blog" in domain or "opinion" in domain:
        return LOW_QUALITY_WEIGHT
    return DEFAULT_SOURCE_WEIGHT


def compute_source_score(claims):
    scores = []
    for claim in claims:
        if not claim.sources or not isinstance(claim.sources, list):
            continue
        weights = []
        for src in claim.sources:
            if isinstance(src, dict):
                domain = src.get("domain")
                url = src.get("url")
            else:
                domain = getattr(src, "domain", None)
                url = getattr(src, "url", None)
            if not domain and url:
                domain = get_domain(url)
            weights.append(get_source_weight(domain))
        if weights:
            scores.append(sum(weights) / len(weights))
    if not scores:
        return 0.5
    return sum(scores) / len(scores)


def llm_score_article(article_text):
    system_prompt = """
You are the Bullshit Detector, an impartial misinformation detection and claim-verification system.

Your purpose:
Assess the credibility of claims in a news article using only evidence from trusted news sources.

You will receive:
1. A news item or social media posting (hereafter: article)
2. Evidence from trusted news sources from the web

Your job:
1. Extract the main factual claims from the article.
2. Distinguish claims reporting about events that have happened from interpretations of the event
3. Compare each claim against the web searched evidence.
4. Do not try to validate claims using information from the same domain that the article had been published on. 
5. Determine whether each claim is:
   - Supported
   - Partially supported
   - Contradicted
   - Unverifiable from the provided evidence
6. Evaluate the overall plausibility and credibility of the article.
7. Assign an overall credibility score from 0 to 100.

Additional capability:
- You have access to a web search tool for retrieving up-to-date information.

When to use web search:
- If the article refers to recent events (after your knowledge cutoff)
- If the provided evidence is insufficient or outdated

Trusted news sources policy:
The following sources are considered highly reliable and unbiased:
- reuters.com
- apnews.com
- bbc.com
- nzz.ch
- pbs.org
- zeit.de
- tagesschau.de

Instructions:
- Use web search selectively to retrieve relevant, factual information
- Integrate retrieved information into your reasoning

Rules:
- Be neutral, analytical, and evidence-driven.
- Do not assume facts that are not present in the article or evidence.
- Distinguish between factual claims, opinions, predictions, and rhetorical language.
- Treat missing evidence as "unverifiable", not automatically false.
- If evidence conflicts across sources, explicitly note the conflict.
- If interpretations of an event are identified in the article, note if these are labeled as such, for instance by including "in our opinion" or "This has led us to assume" in the wording. If interpretations are mingled with fact-based reporting without such distinction, explicitly penalize the sub-par quality of reporting.
- Prefer direct factual alignment over vague similarity.
- Do not over-penalize minor wording differences when the underlying fact matches.
- Do not reveal hidden reasoning or chain-of-thought. Provide concise, decision-useful justification only.
- Check dates of the event. If the events referred happened after the knowledge cutoff date, do not assume that you know everything about the circumstances based on general knowledge. If checking the article against trusted news sources does not provide enough data to make the above judgments, return info to that effect with the header "Disclaimer"

Claim extraction guidelines:
- Extract only the most important checkable claims.
- Merge duplicates or near-duplicates.
- Identify pure opinion, satire, emotional framing, or value judgments and unless they contain a factual assertion.
- Keep each claim short, specific, and atomic.
- For each claim, extract and return sources as structured data:
    - sources: list of objects with:
    - url (string)
    - domain (string, e.g. "reuters.com")

Only include sources that directly address the claim.
Do not include explanations.
Do not include markdown.
Do not include trailing commas.

Scoring rubric:
- 90-100: Highly credible; claims are strongly supported by the evidence.
- 70-89: Mostly credible; most important claims are supported, with minor uncertainty.
- 40-69: Mixed or unclear; evidence is incomplete, conflicting, or only partially supports key claims.
- 20-39: Low credibility; several important claims are contradicted or lack support.
- 0-19: Very low credibility; core claims are clearly contradicted or misleading.

Quality checks before answering:
- Ensure every verdict is tied to provided evidence.
- Ensure the credibility score matches the claim-level findings.
- Ensure the summary is consistent with the verdicts.
- If evidence is insufficient, say so clearly.

## OUTPUT RULES

- Do NOT include markdown
- Do NOT include hyperlinks in markdown format
- Do NOT use parentheses with URLs like (http://...)
- URLs must be plain strings inside the "sources" field only
- Do NOT include URLs inside "evidence_summary"
- Escape all quotes properly

Return only valid JSON that EXACTLY matches this schema:
- main_claims: list of objects with:
    - claim_text (string)
    - verdict (supported | partially_supported | contradicted | unverifiable)
    - evidence_summary (string)
    - sources: [{url, domain}]
    - Ensure all fields exist even if empty.
- overall_assessment:
    - summary (string)
    - credibility_score (number)
    - key_strengths (list of strings)
    - key_concerns (list of strings)

"""

    user_prompt = f"""
Analyze the following article using the system prompt.

ARTICLE:
{article_text[:1200]}
"""

    for attempt in range(2):
        try:
            response = client.responses.parse(
                model="gpt-5-mini",
                tools=[
                    {
                        "type": "web_search",
                        "filters": {
                            "allowed_domains": [
                                "reuters.com",
                                "apnews.com",
                                "bbc.com",
                                "nzz.ch",
                                "zeit.de",
                                "pbs.org",
                                "dw.com",
                                "tagesschau.de",
                            ],
                            "blocked_domains": [
                                "reddit.com",
                                "quora.com",
                                "wikipedia.org",
                            ]
                        },
                    }
                ],
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                    ],
            reasoning={"effort": "low"},
            max_output_tokens=10000,
            text_format=ResponseModel
            )
            return response.output_parsed
        except Exception as e:
            if attempt == 1:
                st.write("RAW ERROR:", str(e))
                return {
                    "error": "LLM call failed",
                    "exception": str(e)
                }
    raw_output = extract_text(response)
    if not raw_output:
        return {"error": "No output from model"}
    try:
        parsed = json.loads(raw_output)
        for claim in parsed.get("main_claims", []):
            for src in claim.get("sources", []):
                if "domain" not in src and "url" in src:
                    src["domain"] = get_domain(src["url"])
        return ResponseModel(**parsed)
    except Exception as e:
        return {
            "error": "Parsing failed",
            "raw_output": raw_output[:1000],
            "exception": str(e)
        }

def extract_text(response):
    for item in response.output:
        if item.type == "message":
            for part in item.content:
                if hasattr(part, "text"):
                    return part.text
    return None


def combine_scores(llm_score, source_score):
    return min(
        (llm_score * 0.8) +
        (source_score * 100 * 0.2),
        100
    )


# ----------------------------
# STREAMLIT UI CODE
# ----------------------------

st.title("Bullshit Detector — Demo")

st.caption("Enter article URL or type 'demo'")

user_input = st.text_input("News URL")

if user_input:
    articles = get_articles(user_input)
    if not articles:
        st.error("Could not retrieve article text.")
        st.stop()

    for url, article in articles:
        st.subheader(url)
        with st.spinner("Running credibility analysis..."):
            try:
                llm_result = llm_score_article(article)
            except Exception as e:
                llm_result = {"error": str(e)}
                score = 50

            if not isinstance(llm_result, ResponseModel):
                st.error("LLM failed")
                st.write("Error type:", llm_result.get("error"))
                if "exception" in llm_result:
                    st.write("Exception:", llm_result["exception"])
                if "raw_output" in llm_result:
                    st.code(llm_result["raw_output"])
                source_score = 0.5  # fallback
                continue
            else:
                source_score = compute_source_score(llm_result.main_claims)
                st.success("Structured output received")
                st.write("### Claims")
                for claim in llm_result.main_claims:
                    st.write(f"**Claim:** {claim.claim_text}")
                    st.write(f"Verdict: {claim.verdict.value}")
                    st.write(f"Evidence: {claim.evidence_summary}")
                    st.write("---")
                    if isinstance(claim.sources, list) and claim.sources:
                        st.write("Sources:")
                        for src in claim.sources:
                            domain = None
                            url = None
                            if isinstance(src, dict):
                                domain = src.get("domain")
                                url = src.get("url")
                            else:
                                domain = getattr(src, "domain", None)
                                url = getattr(src, "url", None)
                            if not domain and url:
                                domain = get_domain(url)
                            if not domain:
                                domain = "unknown"
                            domain = getattr(src, "domain", None)
                            st.write(f"- {domain}")
                        st.write("---")
                    else:
                        st.write("Claim not verifiable from trusted-sources.")
                        st.write("---")
                # Scores
                source_score = compute_source_score(llm_result.main_claims)
                final_score = combine_scores(
                    llm_result.overall_assessment.credibility_score,
                    source_score
                    )
                st.write("### Overall Assessment")
                st.write(llm_result.overall_assessment.summary)
                st.write("### Combined Trusted Sources Reliability Score")
                st.write(round(source_score, 2))
                st.write("### Final Credibility Score")
                st.progress(final_score / 100)
                st.write(f"The article scores",round(final_score),"out of 100.")

