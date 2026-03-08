import random

activities = {
    'happy': [
        " Listen to your favorite upbeat songs!",
        " Call a friend and share your joy!",
        "Go for a walk in nature!"
    ],
    'sad': [
        " Listen to calming lo-fi music.",
        "Write your thoughts in a journal.",
        "Treat yourself to your favorite snack."
    ],
    'angry': [
        "Take deep breaths — inhale… exhale…",
        " Try some exercise or boxing workout!",
        " Channel it into creativity — paint or draw."
    ],
    'neutral': [
        " Relax with a cup of coffee.",
        "Watch your favorite comfort show.",
        "Play a casual game to unwind."
    ],
    'fear': [
        " Talk to someone you trust.",
        "Try guided meditation for 5 minutes.",
        " Read something uplifting."
    ],
    'disgust': [
        " Step outside for fresh air.",
        " Listen to peaceful instrumental music.",
        "Clean or organize your space — it helps!"
    ]
}

quotes = {
    'happy': ["“Happiness is not out there, it’s in you.” — Unknown"],
    'sad': ["“Tough times never last, but tough people do.” — Robert Schuller"],
    'angry': ["“For every minute you are angry, you lose sixty seconds of happiness.” — Emerson"],
    'neutral': ["“Every day may not be good, but there’s something good in every day.”"],
    'fear': ["“Feel the fear and do it anyway.” — Susan Jeffers"],
    'disgust': ["“You can’t control what happens, but you can control your reaction.”"]
}

songs = {
    'happy': ["Happy - Pharrell Williams", "Can’t Stop the Feeling - Justin Timberlake"],
    'sad': ["Someone Like You -Adele", "Let Her Go -Passenger"],
    'angry': ["In The End - Linkin Park", "Lose Yourself - Eminem"],
    'neutral': ["Weightless - Marconi Union", "Sunflower - Post Malone"],
    'fear': ["Brave  Sara Bareilles", "Fight Song - Rachel Platten"],
    'disgust': ["Beautiful - Christina Aguilera", "Shake It Off -Taylor Swift"]
}

def get_recommendations(emotion):
    return {
        "activities": random.choice(activities.get(emotion, activities['neutral'])),
        "quote": random.choice(quotes.get(emotion, quotes['neutral'])),
        "song": random.choice(songs.get(emotion, songs['neutral']))
    }
