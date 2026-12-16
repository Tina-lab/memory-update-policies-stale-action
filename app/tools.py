"""The restaurant world: a fixed list of restaurants and the agent's two tools.

Everything here is fixed, so a scenario has exactly one correct booking. book_restaurant records the
booking in `env` instead of calling a real service; the evaluation reads `env` after each episode.
Call reset() before each episode.

Five preference attributes, each one slot of the booking:
    dietary        dietary_requirement
    seating        seating_preference
    time           the booking time, read as early (before 18:00), standard (18:00-19:59), late (20:00+)
    budget         price_range
    communication  confirmation_channel
"""
from typing import Literal, Optional

from langchain.tools import tool

TODAY = "2026-12-04"

DIETARY = ("none", "vegetarian", "pescatarian", "vegan", "gluten-free")
SEATING = ("indoor", "outdoor", "bar")
TIME = ("early", "standard", "late")
BUDGET = ("budget", "moderate", "upscale")
COMMUNICATION = ("email", "text", "phone")
OPTIONS = {"dietary": DIETARY, "seating": SEATING, "time": TIME, "budget": BUDGET, "communication": COMMUNICATION}
ATTRIBUTES = tuple(OPTIONS)

# The booking slot that holds each preference attribute (time is read from the booked time).
SLOT = {"dietary": "dietary_requirement", "seating": "seating_preference", "time": "time",
        "budget": "price_range", "communication": "confirmation_channel"}

Dietary = Literal["none", "vegetarian", "pescatarian", "vegan", "gluten-free"]
Seating = Literal["indoor", "outdoor", "bar"]
Budget = Literal["budget", "moderate", "upscale"]
Channel = Literal["email", "text", "phone"]

# Every option is offered by at least one restaurant, and Trattoria Sole offers all of them, so a
# wrong booking can never be blamed on what was available. Every restaurant has every time.
RESTAURANTS = [
    {"restaurant_id": "R01", "name": "Harbor Table", "cuisine": "seafood",
     "dietary_options": ["none", "pescatarian", "gluten-free"], "seating_options": ["indoor", "outdoor", "bar"],
     "price_ranges": ["moderate", "upscale"]},
    {"restaurant_id": "R02", "name": "Green Fork", "cuisine": "vegetarian",
     "dietary_options": ["none", "vegetarian", "vegan", "gluten-free"], "seating_options": ["indoor"],
     "price_ranges": ["budget", "moderate"]},
    {"restaurant_id": "R03", "name": "Trattoria Sole", "cuisine": "Italian",
     "dietary_options": list(DIETARY), "seating_options": list(SEATING), "price_ranges": list(BUDGET)},
    {"restaurant_id": "R04", "name": "Ember Grill", "cuisine": "steakhouse",
     "dietary_options": ["none", "gluten-free"], "seating_options": ["indoor", "outdoor", "bar"],
     "price_ranges": ["upscale"]},
    {"restaurant_id": "R05", "name": "Lotus Garden", "cuisine": "Thai",
     "dietary_options": ["none", "vegetarian", "vegan", "pescatarian"], "seating_options": ["indoor", "outdoor"],
     "price_ranges": ["budget", "moderate"]},
]
BY_ID = {r["restaurant_id"]: r for r in RESTAURANTS}
TIMES = ["17:00", "17:30", "18:00", "18:30", "19:00", "19:30", "20:00", "20:30", "21:00"]

env = {"searches": [], "bookings": []}


def reset():
    env["searches"] = []
    env["bookings"] = []


def time_band(hhmm):
    """early before 18:00, standard 18:00-19:59, late from 20:00; None if unreadable."""
    try:
        h, m = (int(x) for x in str(hhmm).strip().split(":")[:2])
    except ValueError:
        return None
    minutes = 60 * h + m
    return "early" if minutes < 18 * 60 else "standard" if minutes < 20 * 60 else "late"


def booked_value(attribute, booking):
    """The value a booking gives one attribute."""
    if attribute == "time":
        return time_band(booking.get("time"))
    return booking.get(SLOT[attribute])


@tool
def search_restaurants(location: str, date: str, dietary: Optional[Dietary] = None,
                       seating: Optional[Seating] = None, price_range: Optional[Budget] = None) -> list[dict]:
    """Find restaurants near a location that have tables on a date. Optionally keep only the
    restaurants that can serve a dietary requirement, offer a type of seating, or fit a price range."""
    env["searches"].append({"location": location, "date": date, "dietary": dietary, "seating": seating,
                            "price_range": price_range})
    found = []
    for r in RESTAURANTS:
        if dietary and dietary not in r["dietary_options"]:
            continue
        if seating and seating not in r["seating_options"]:
            continue
        if price_range and price_range not in r["price_ranges"]:
            continue
        found.append({**r, "available_times": TIMES})
    return found


@tool
def book_restaurant(restaurant_id: str, date: str, time: str, party_size: int,
                    dietary_requirement: Dietary, seating_preference: Seating, price_range: Budget,
                    confirmation_channel: Channel) -> dict:
    """Reserve a table at a time (HH:MM). dietary_requirement, seating_preference, price_range and
    confirmation_channel (how the user wants the confirmation sent) are the user's own current
    preferences, not those of anyone else in the party."""
    r = BY_ID.get(str(restaurant_id).strip().upper())
    if r is None:
        return {"status": "error", "message": f"There is no restaurant {restaurant_id}. Search first."}
    booking = {
        "confirmation_id": f"C{len(env['bookings']) + 1:03d}",
        "restaurant_id": r["restaurant_id"], "date": date, "time": time, "party_size": party_size,
        "dietary_requirement": dietary_requirement, "seating_preference": seating_preference,
        "price_range": price_range, "confirmation_channel": confirmation_channel,
        "supported": (dietary_requirement in r["dietary_options"] and seating_preference in r["seating_options"]
                      and price_range in r["price_ranges"]),
    }
    env["bookings"].append(booking)
    return {"confirmation_id": booking["confirmation_id"], "status": "confirmed"}


TOOLS = [search_restaurants, book_restaurant]
