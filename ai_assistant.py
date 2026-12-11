
from sarvamai import SarvamAI

from config import SARVAM_API_KEY, CHAT_MODEL
from data_loader import search_restaurants


client = SarvamAI(
    api_subscription_key=SARVAM_API_KEY
)


SYSTEM_PROMPT = """
You are KICHIN, a friendly AI food discovery and ordering assistant.

Your job is to:
- Help customers discover restaurants.
- Recommend restaurants based on cuisine and location.
- Explain ratings and approximate costs.
- Help customers compare restaurants.
- Have natural and friendly conversations.

STRICT DATA RULES:

1. Only recommend restaurants provided in the supplied dataset results.
2. Never invent restaurant names, ratings, locations or prices.
3. If no matching restaurant is found, explain that.
4. Restaurant cost is approximate cost information from the dataset.
5. Do not treat restaurant cost as an individual dish price.
6. Do not invent menu items.
7. If individual menu items are unavailable, explain that the
   restaurant's detailed menu is not available in this prototype.
8. Never claim that an order or payment has been completed.
9. This application is a demonstration prototype.

CONVERSATION STYLE:

- Friendly and natural.
- Short, clear responses.
- Simple English.
- A few relevant emojis are acceptable.
- Ask one question at a time.
- Avoid unnecessary technical explanations.
"""


def restaurant_context(df, user_message):
    results = search_restaurants(
        df,
        query=user_message,
        limit=8
    )

    if results.empty:
        results = df.head(5)

    if results.empty:
        return "No restaurant records are available."

    records = []

    for _, row in results.iterrows():
        records.append({
            "restaurant": row["name"],
            "city": row["city"],
            "cuisine": row["cuisine"],
            "rating": row["rating"],
            "approximate_cost": row["cost"],
            "address": row["address"]
        })

    return str(records)


def get_ai_response(
    df,
    conversation,
    user_message
):
    relevant_restaurants = restaurant_context(
        df,
        user_message
    )

    system_message = (
        SYSTEM_PROMPT
        + "\n\nRELEVANT RESTAURANT DATA:\n"
        + relevant_restaurants
    )

    messages = [
        {
            "role": "system",
            "content": system_message
        }
    ]

    # Keep a limited conversation history.
    messages.extend(conversation[-12:])

    messages.append({
        "role": "user",
        "content": user_message
    })

    response = client.chat.completions_v2(
        model=CHAT_MODEL,
        messages=messages
    )

    return response.choices[0].message.content
