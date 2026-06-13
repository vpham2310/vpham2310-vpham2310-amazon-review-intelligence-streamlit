import re
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(
    page_title="Amazon Review Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "prototype_output.csv"
REQUIRED_COLUMNS = ["reviews.text", "reviews.rating"]
OPTIONAL_COLUMNS = [
    "reviews.date", "reviews.title", "actual_sentiment", "predicted_sentiment",
    "vader_compound", "topic_name", "risk_level", "high_risk_flag"
]

RISK_KEYWORDS = [
    "broken", "defective", "return", "refund", "waste", "not work", "does not work",
    "poor", "bad", "issue", "problem", "failed", "failure", "fake", "damaged",
    "terrible", "disappointed", "worst", "useless", "stopped working", "freeze",
    "slow", "charger", "charge", "battery", "overheated", "replacement", "crash"
]

TOPIC_RULES = {
    "Charging or battery issue": ["charger", "charge", "charging", "battery", "refund", "return", "money", "waste"],
    "Slow performance or freezing": ["slow", "freeze", "frozen", "lag", "performance", "crash", "speed", "response"],
    "App or usability issue": ["apps", "app", "book", "setup", "screen", "usability", "confusing", "hard to use"],
    "Alexa or Echo issue": ["alexa", "echo", "music", "question", "answer", "voice", "speaker", "light"],
    "Streaming device issue": ["fire stick", "stick", "stream", "streaming", "roku", "cable", "tv", "box"],
    "Kindle or Fire device experience": ["kindle", "fire", "device", "reading", "screen", "amazon", "tablet"]
}

CUSTOMER_SEGMENTS = {
    "Customer service team": "Use the review issue queue to decide which reviews need immediate response.",
    "Product manager": "Use repeated issue themes to prioritise product fixes and sprint backlog items.",
    "Marketing manager": "Use sentiment and issue patterns to monitor brand risk and prepare weekly updates.",
    "Operations manager": "Use batch upload to refresh review monitoring after receiving new customer feedback."
}

analyzer = SentimentIntensityAnalyzer()


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return standardise_columns(df)


def standardise_columns(df):
    df = df.copy()
    for col in REQUIRED_COLUMNS + OPTIONAL_COLUMNS:
        if col not in df.columns:
            if col == "reviews.rating":
                df[col] = np.nan
            elif col == "high_risk_flag":
                df[col] = False
            else:
                df[col] = ""
    df["reviews.rating"] = pd.to_numeric(df["reviews.rating"], errors="coerce")
    df["reviews.text"] = df["reviews.text"].astype(str)
    if "reviews.date" in df.columns:
        df["reviews.date"] = pd.to_datetime(df["reviews.date"], errors="coerce")
    if "risk_level" in df.columns:
        df["risk_level"] = df["risk_level"].replace({"": "Low Risk"}).fillna("Low Risk")
    return df


def rating_to_label(rating):
    if pd.isna(rating):
        return "Unknown"
    if rating >= 4:
        return "Satisfied"
    if rating <= 2:
        return "Dissatisfied"
    return "Mixed / Neutral"


def vader_to_label(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def find_keywords(text):
    text_l = str(text).lower()
    return sorted({kw for kw in RISK_KEYWORDS if kw in text_l})


def infer_topic(text):
    text_l = str(text).lower()
    scores = {topic: sum(1 for kw in kws if kw in text_l) for topic, kws in TOPIC_RULES.items()}
    best = max(scores, key=scores.get)
    return (best if scores[best] > 0 else "General review / no clear issue", scores)


def customer_concern_score(vader_score, rating, keywords):
    """0 to 100 operational score. Unlike VADER, this changes when rating changes."""
    rating = 3 if pd.isna(rating) else float(rating)
    text_component = max(0, -float(vader_score)) * 45
    rating_component = ((5 - rating) / 4) * 40
    keyword_component = min(len(keywords), 5) * 3
    return int(round(min(100, text_component + rating_component + keyword_component)))


def classify_review(text, rating):
    score = analyzer.polarity_scores(str(text))["compound"]
    text_sentiment = vader_to_label(score)
    rating_label = rating_to_label(rating)
    keywords = find_keywords(text)
    topic, topic_scores = infer_topic(text)
    concern = customer_concern_score(score, rating, keywords)

    high_risk = (
        (rating <= 2 and score <= -0.05)
        or (rating <= 3 and len(keywords) > 0 and score <= -0.20)
        or concern >= 65
    )
    review_needed = (
        (rating <= 2 and score > 0.20)
        or (rating >= 4 and score < -0.20)
    )

    if high_risk:
        risk_level = "Critical"
        action = "Respond within 24 hours and add this issue to the product or service recovery queue."
    elif review_needed:
        risk_level = "Needs review"
        action = "Check manually because the star rating and written sentiment do not fully match."
    elif concern >= 40 or rating <= 2 or text_sentiment == "Negative":
        risk_level = "Monitor"
        action = "Add to the weekly issue review and watch for repeated complaints."
    else:
        risk_level = "Normal"
        action = "No immediate action required. Keep for trend monitoring."

    return {
        "rating_label": rating_label,
        "text_sentiment": text_sentiment,
        "vader_compound": round(float(score), 4),
        "customer_concern_score": concern,
        "risk_level": risk_level,
        "high_risk_flag": risk_level == "Critical",
        "review_needed": review_needed,
        "risk_keywords": keywords,
        "topic_name": topic,
        "topic_scores": topic_scores,
        "recommended_action": action,
    }


def score_dataframe(df):
    df = standardise_columns(df)
    rows = []
    progress = st.progress(0, text="Analysing customer reviews...")
    n = len(df)
    for i, row in df.iterrows():
        rows.append(classify_review(row["reviews.text"], row["reviews.rating"]))
        if n and i % max(1, n // 20) == 0:
            progress.progress(min((i + 1) / n, 1.0), text="Analysing customer reviews...")
    progress.empty()
    result_df = pd.DataFrame(rows)
    return pd.concat([df.reset_index(drop=True), result_df], axis=1)


def safe_counts(df, col):
    if col not in df.columns or df.empty:
        return pd.DataFrame({col: [], "count": []})
    out = df[col].fillna("Unknown").replace("", "Unknown").value_counts().reset_index()
    out.columns = [col, "count"]
    return out


def render_bar(df, x_col, y_col, title):
    if df.empty:
        st.info("No records match the current selection.")
        return
    chart = alt.Chart(df).mark_bar(cornerRadius=4).encode(
        x=alt.X(f"{y_col}:Q", title="Number of reviews"),
        y=alt.Y(f"{x_col}:N", sort="-x", title=None),
        tooltip=[x_col, y_col]
    ).properties(title=title, height=max(240, 30 * len(df)))
    st.altair_chart(chart, use_container_width=True)


def downloadable_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def build_digest(df):
    total = len(df)
    critical = int((df["risk_level"].isin(["Critical", "High Risk"])).sum()) if "risk_level" in df else 0
    monitor = int((df["risk_level"].isin(["Monitor", "Medium Risk"])).sum()) if "risk_level" in df else 0
    negative = int((df.get("predicted_sentiment", df.get("text_sentiment", pd.Series(dtype=str))).astype(str).str.lower() == "negative").sum())
    topic_col = "topic_name"
    topic_df = df[df[topic_col].astype(str).str.lower().ne("no_complaint_topic")] if topic_col in df else df
    top_topics = safe_counts(topic_df, topic_col).head(5)
    topic_text = "\n".join([f"- {r[topic_col]}: {r['count']} reviews" for _, r in top_topics.iterrows()]) or "- No major issue theme detected"
    priority = "High" if critical > 0 else "Medium" if monitor > 0 or negative > 0 else "Low"
    next_action = (
        "Assign owner for critical reviews and convert repeated issue themes into customer recovery or product backlog actions."
        if priority == "High" else
        "Monitor repeated issues and prepare a short update for the next product or customer meeting."
        if priority == "Medium" else
        "Continue routine monitoring. No escalation is required this week."
    )
    return total, critical, monitor, negative, priority, topic_text, next_action


def app_header():
    st.title("Amazon Review Intelligence System")
    st.caption("A customer feedback tool for detecting urgent reviews, complaint themes and weekly action priorities.")


def main():
    app_header()
    df = load_data()

    st.sidebar.title("Functions")
    page = st.sidebar.radio(
        "Select a function",
        [
            "Home",
            "Review Analysis System",
            "Review Batch Upload",
            "Customer Issue Queue",
            "Weekly Insight Summary",
            "System Performance"
        ]
    )

    if page == "Home":
        st.subheader("What this system does")
        st.write(
            "This system helps teams turn Amazon customer reviews into action. "
            "Users can analyse one review, upload a new review file, filter urgent issues, and create a weekly customer insight summary."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Reviews in system", f"{len(df):,}")
        c2.metric("High-risk reviews", f"{int((df['risk_level'] == 'High Risk').sum()):,}")
        c3.metric("Negative text sentiment", f"{int((df['predicted_sentiment'] == 'negative').sum()):,}")
        c4.metric("Issue themes", f"{df['topic_name'].replace('No_Complaint_Topic', np.nan).nunique()}")

        st.subheader("Who uses it")
        for user, purpose in CUSTOMER_SEGMENTS.items():
            st.markdown(f"**{user}:** {purpose}")

        st.subheader("How to use the system")
        st.markdown(
            """
            1. Use **Review Analysis System** to test one customer review and receive a recommended action.  
            2. Use **Review Batch Upload** to upload new review data and refresh risk scoring.  
            3. Use **Customer Issue Queue** to filter urgent reviews for follow-up.  
            4. Use **Weekly Insight Summary** to generate a customer-ready management summary.
            """
        )

    elif page == "Review Analysis System":
        st.subheader("Analyse one customer review")
        st.write("Enter a customer review and star rating. The system returns sentiment, urgency, likely issue theme and recommended action.")
        st.info("Note: the VADER text score is based on review wording only. The Customer Concern Score combines wording, star rating and risk keywords, so it changes when the rating changes.")

        examples = {
            "Battery issue": "The tablet stopped working after two weeks. Battery does not charge and I want a refund.",
            "Usability issue": "The tablet is okay, but setup was confusing and some apps are hard to use.",
            "Positive review": "I love this tablet. The screen is clear and it is great for reading books.",
            "Write my own": ""
        }
        selected = st.selectbox("Example review", list(examples.keys()))
        review_text = st.text_area("Customer review", value=examples[selected], height=150)
        rating = st.slider("Star rating", 1, 5, 2)

        # Live calculation, so changing text or rating immediately updates the result.
        result = classify_review(review_text, rating) if review_text.strip() else None
        if result:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Rating meaning", result["rating_label"])
            c2.metric("Text sentiment", result["text_sentiment"])
            c3.metric("VADER text score", result["vader_compound"])
            c4.metric("Customer concern score", f"{result['customer_concern_score']}/100")
            c5.metric("Action level", result["risk_level"])

            st.subheader("Recommended customer action")
            if result["risk_level"] == "Critical":
                st.error(result["recommended_action"])
            elif result["risk_level"] == "Needs review":
                st.warning(result["recommended_action"])
            else:
                st.success(result["recommended_action"])

            st.subheader("Issue explanation")
            explanation = pd.DataFrame([
                {"Evidence": "Review wording", "Result": result["text_sentiment"], "Why it matters": "Detects emotional tone from the original customer text."},
                {"Evidence": "Star rating", "Result": f"{rating} star / {result['rating_label']}", "Why it matters": "Shows whether the customer is satisfied, mixed, or dissatisfied."},
                {"Evidence": "Risk keywords", "Result": ", ".join(result["risk_keywords"]) or "None detected", "Why it matters": "Signals service recovery issues such as refund, battery, broken, or not working."},
                {"Evidence": "Issue theme", "Result": result["topic_name"], "Why it matters": "Routes the review to the right product or customer service queue."},
                {"Evidence": "Concern score", "Result": f"{result['customer_concern_score']}/100", "Why it matters": "Combines sentiment, rating and keywords into one operational priority score."},
            ])
            st.dataframe(explanation, use_container_width=True, hide_index=True)

    elif page == "Review Batch Upload":
        st.subheader("Upload a new review file")
        st.write("Upload a CSV file with at least two columns: `reviews.text` and `reviews.rating`. The system will check the file and score each review.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            user_df = pd.read_csv(uploaded)
            st.dataframe(user_df.head(10), use_container_width=True)
            missing = [c for c in REQUIRED_COLUMNS if c not in user_df.columns]
            if missing:
                st.error("File check failed. Missing: " + ", ".join(missing))
            else:
                st.success("File check passed. The review file is ready for analysis.")
                if st.button("Analyse uploaded reviews", type="primary"):
                    st.session_state["scored_upload"] = score_dataframe(user_df)
        scored = st.session_state.get("scored_upload")
        if scored is not None:
            st.subheader("Analysis output")
            c1, c2, c3 = st.columns(3)
            c1.metric("Reviews analysed", f"{len(scored):,}")
            c2.metric("Critical reviews", f"{int((scored['risk_level'] == 'Critical').sum()):,}")
            c3.metric("Average concern score", f"{scored['customer_concern_score'].mean():.1f}/100")
            cols = ["reviews.rating", "text_sentiment", "vader_compound", "customer_concern_score", "topic_name", "risk_level", "recommended_action", "reviews.text"]
            st.dataframe(scored[cols].head(100), use_container_width=True, hide_index=True)
            st.download_button("Download analysed reviews", downloadable_csv(scored), "analysed_reviews.csv", "text/csv")

    elif page == "Customer Issue Queue":
        st.subheader("Customer issue queue")
        st.write("Filter reviews to identify which customer issues need follow-up first.")
        c1, c2, c3 = st.columns(3)
        with c1:
            rating_filter = st.multiselect("Star rating", [1.0, 2.0, 3.0, 4.0, 5.0], default=[1.0, 2.0, 3.0])
        with c2:
            risk_filter = st.multiselect("Current risk level", sorted(df["risk_level"].dropna().unique().tolist()), default=[r for r in ["High Risk", "Medium Risk"] if r in df["risk_level"].unique()])
        with c3:
            sentiment_filter = st.multiselect("Text sentiment", sorted(df["predicted_sentiment"].dropna().unique().tolist()), default=["negative", "neutral"])

        filtered = df.copy()
        if rating_filter:
            filtered = filtered[filtered["reviews.rating"].isin(rating_filter)]
        if risk_filter:
            filtered = filtered[filtered["risk_level"].isin(risk_filter)]
        if sentiment_filter:
            filtered = filtered[filtered["predicted_sentiment"].isin(sentiment_filter)]

        total, critical, monitor, negative, priority, topic_text, next_action = build_digest(filtered.rename(columns={"predicted_sentiment": "predicted_sentiment"}))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reviews selected", f"{total:,}")
        k2.metric("High risk", f"{int((filtered['risk_level'] == 'High Risk').sum()):,}")
        k3.metric("Negative sentiment", f"{int((filtered['predicted_sentiment'] == 'negative').sum()):,}")
        k4.metric("Priority", priority)
        st.info("Suggested team action: " + next_action)

        left, right = st.columns(2)
        with left:
            render_bar(safe_counts(filtered, "topic_name").head(8), "topic_name", "count", "Main issue themes")
        with right:
            render_bar(safe_counts(filtered, "predicted_sentiment"), "predicted_sentiment", "count", "Customer sentiment mix")

        st.subheader("Reviews for follow-up")
        cols = ["reviews.rating", "predicted_sentiment", "vader_compound", "topic_name", "risk_level", "reviews.text"]
        st.dataframe(filtered[cols].head(100), use_container_width=True, hide_index=True)
        st.download_button("Download issue queue", downloadable_csv(filtered[cols]), "customer_issue_queue.csv", "text/csv")

    elif page == "Weekly Insight Summary":
        st.subheader("Generate weekly customer insight summary")
        st.write("Create a short summary that can be shared with customer service, product, and marketing teams.")
        scope = st.radio("Summary scope", ["All reviews", "High-risk reviews", "Negative sentiment reviews"], horizontal=True)
        digest_df = df.copy()
        if scope == "High-risk reviews":
            digest_df = digest_df[digest_df["risk_level"] == "High Risk"]
        elif scope == "Negative sentiment reviews":
            digest_df = digest_df[digest_df["predicted_sentiment"] == "negative"]
        total, critical, monitor, negative, priority, topic_text, next_action = build_digest(digest_df)
        summary = f"""Amazon Review Intelligence - Weekly Customer Summary
Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}

Review scope: {scope}
Reviews analysed: {total:,}
High-risk reviews: {int((digest_df['risk_level'] == 'High Risk').sum()):,}
Negative sentiment reviews: {int((digest_df['predicted_sentiment'] == 'negative').sum()):,}
Priority level: {priority}

Main customer issue themes:
{topic_text}

Recommended next action:
{next_action}

Suggested ownership:
- Customer service: respond to urgent reviews.
- Product team: review repeated defect or usability themes.
- Marketing team: monitor brand-risk wording and prepare leadership update.
"""
        st.text_area("Summary", summary, height=340)
        st.download_button("Download summary", summary.encode("utf-8"), "weekly_customer_summary.txt", "text/plain")

    elif page == "System Performance":
        st.subheader("System performance")
        st.write("This page explains what the current system can do and where human review is still required.")
        perf = pd.DataFrame([
            ["Review analysis", "Available", "Single review sentiment, concern score, issue theme and recommended action."],
            ["Batch upload", "Available", "New CSV files can be checked and scored in the app."],
            ["Customer issue queue", "Available", "Teams can filter high-risk or negative reviews for follow-up."],
            ["Weekly customer summary", "Available", "The app can generate a management-ready customer insight summary."],
            ["Model caution", "Human review required", "VADER is a baseline text model. Sarcasm, short reviews and rating-text conflicts should be checked manually."],
            ["Future improvement", "Next version", "A supervised model and explainability layer can improve negative-class accuracy and trust."],
        ], columns=["Function", "Status", "Explanation"])
        st.dataframe(perf, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
