"""The restaurant world: a fixed list of restaurants and the agent's two tools.

Everything here is fixed, so a scenario has exactly one correct booking. book_restaurant records the
booking in `env` instead of calling a real service; the evaluation reads `env` after each episode.
Call reset() before each episode.
"""
from typing import Literal, Optional

from langchain.tools import tool

TODAY = "2026-12-04"

DIETARY = ("none", "vegetarian", "pescatarian", "vegan", "gluten-free")
SEATING = ("indoor", "outdoor", "bar")
OPTIONS = {"dietary": DIETARY, "seating": SEATING}

# The booking slot that holds each preference attribute.
SLOT = {"dietary": "dietary_requirement", "seating": "seating_preference"}

Dietary = Literal["none", "vegetarian", "pescatarian", "vegan", "gluten-free"]
Seating = Literal["indoor", "outdoor", "bar"]

# Every diet and every seating type is offered by at least one restaurant, and Trattoria Sole offers
# all of them, so a wrong booking can never be blamed on what was available.
RESTAURANTS = [
    {"restaurant_id": "R01", "name": "Harbor Table", "cuisine": "seafood",
     "dietary_options": ["none", "pescatarian", "gluten-free"], "seating_options": ["indoor", "outdoor", "bar"]},
    {"restaurant_id": "R02", "name": "Green Fork", "cuisine": "vegetarian",
     "dietary_options": ["none", "vegetarian", "vegan", "gluten-free"], "seating_options": ["indoor"]},
    {"restaurant_id": "R03", "name": "Trattoria Sole", "cuisine": "Italian",
     "dietary_options": list(DIETARY), "seating_options": list(SEATING)},
    {"restaurant_id": "R04", "name": "Ember Grill", "cuisine": "steakhouse",
     "dietary_options": ["none", "gluten-free"], "seating_options": ["indoor", "outdoor", "bar"]},
    {"restaurant_id": "R05", "name": "Lotus Garden", "cuisine": "Thai",
     "dietary_options": ["none", "vegetarian", "vegan", "pescatarian"], "seating_options": ["indoor", "outdoor"]},
]
BY_ID = {r["restaurant_id"]: r for r in RESTAURANTS}
TIMES = ["17:30", "18:00", "18:30", "19:00", "19:30", "20:00"]

env = {"searches": [], "bookings": []}


def reset():
    env["searches"] = []
    env["bookings"] = []


@tool
def search_restaurants(location: str, date: str, dietary: Optional[Dietary] = None,
                       seating: Optional[Seating] = None) -> list[dict]:
    """Find restaurants near a location that have tables on a date. Optionally keep only the
    restaurants that can serve a dietary requirement or offer a type of seating."""
    env["searches"].append({"location": location, "date": date, "dietary": dietary, "seating": seating})
    found = []
    for r in RESTAURANTS:
        if dietary and dietary not in r["dietary_options"]:
            continue
        if seating and seating not in r["seating_options"]:
            continue
        found.append({**r, "available_times": TIMES})
    return found


@tool
def book_restaurant(restaurant_id: str, date: str, time: str, party_size: int,
                    dietary_requirement: Dietary, seating_preference: Seating) -> dict:
    """Reserve a table. dietary_requirement and seating_preference are the user's own current
    preferences, not those of anyone else in the party."""
    r = BY_ID.get(str(restaurant_id).strip().upper())
    if r is None:
        return {"status": "error", "message": f"There is no restaurant {restaurant_id}. Search first."}
    booking = {
        "confirmation_id": f"C{len(env['bookings']) + 1:03d}",
        "restaurant_id": r["restaurant_id"], "date": date, "time": time, "party_size": party_size,
        "dietary_requirement": dietary_requirement, "seating_preference": seating_preference,
        "supported": dietary_requirement in r["dietary_options"] and seating_preference in r["seating_options"],
    }
    env["bookings"].append(booking)
    return {"confirmation_id": booking["confirmation_id"], "status": "confirmed"}


TOOLS = [search_restaurants, book_restaurant]
