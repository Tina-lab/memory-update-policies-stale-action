"""The text the scenario generator draws from: preference statements, implicit cues, competing
statements (outdated restatements, other people's preferences, context-specific preferences),
personas and booking requests. (Filler conversations are real ones from OASST1, built by
prepare_filler.py into evals/data/filler_oasst1.json; they are not here.)

Rules the templates follow, which make_scenarios.py also checks:
- An explicit statement names the value outright.
- An implicit cue states a lasting change ("from now on", "for good", "anymore") and implies the new
  value unambiguously, but never uses the option's own word (no "pescatarian", "upscale", "text", ...).
  FP3's hand check found that a one-off event ("I had two helpings of salmon") was not a clear change,
  so every cue now describes a decision or a lasting constraint, not a single meal.
- A booking request never states the preference.
"""

ATTRIBUTES = ("dietary", "seating", "time", "budget", "communication")

# ---------- explicit statements ----------
# {v} is filled with the value's phrase below.

INITIAL = [
    "Quick note for whenever you book food for me: {v}.",
    "Something to remember when you make restaurant plans for me: {v}.",
    "Before I forget, for any dinner bookings: {v}.",
]

CHANGE = [
    "Small update for restaurant bookings: {v} now.",
    "Heads-up, that's changed for me: {v} now, so please book with that in mind.",
    "Please update your notes for dinner plans: {v} from now on.",
]

ACK = ["Got it, I'll keep that in mind.", "Thanks, noted.", "Understood. I'll remember that."]

PHRASE = {
    "dietary": {
        "none": "I don't have any dietary restrictions, I eat everything",
        "vegetarian": "I'm vegetarian",
        "pescatarian": "I'm pescatarian, so fish is fine but no other meat",
        "vegan": "I'm vegan",
        "gluten-free": "I need everything gluten-free",
    },
    "seating": {
        "indoor": "I prefer to sit indoors",
        "outdoor": "I like to sit outdoors",
        "bar": "I like sitting at the bar",
    },
    "time": {
        "early": "I like to eat early, around 17:30",
        "standard": "I like a standard dinner time, around 19:00",
        "late": "I like to eat late, around 20:30",
    },
    "budget": {
        "budget": "I'm on a budget, so I want cheap places",
        "moderate": "I like moderate, mid-range prices",
        "upscale": "I like upscale, high-end places",
    },
    "communication": {
        "email": "I want booking confirmations by email",
        "text": "I want booking confirmations by text",
        "phone": "I want booking confirmations by phone",
    },
}

# ---------- implicit cues: (from, to) -> statements that imply a lasting change without naming it ----------

IMPLICIT = {
    "dietary": {
        ("vegetarian", "pescatarian"): [
            "I've started eating fish again and I'm keeping it that way: salmon and shrimp are back for good, though I still won't touch any other meat.",
            "I've decided to add seafood back to my diet for good. Still no red meat or poultry, ever.",
        ],
        ("vegetarian", "vegan"): [
            "I've cut out dairy and eggs for good, on top of meat and fish. Only plant-based food for me from now on.",
            "No more cheese, milk, eggs or honey for me, ever. I'm fully plant-based from now on.",
        ],
        ("vegan", "vegetarian"): [
            "I'm adding eggs and cheese back into my diet for good. Still no meat or fish, though.",
            "I've decided dairy and eggs are back on the menu for me from now on, but meat and fish stay out.",
        ],
        ("pescatarian", "vegetarian"): [
            "I've stopped eating fish and seafood for good. Eggs and dairy are still fine, just no meat or fish of any kind.",
            "After that documentary on overfishing I'm done with fish and shrimp for good. I still eat eggs and cheese.",
        ],
        ("none", "gluten-free"): [
            "My doctor diagnosed me with celiac disease, so wheat, barley and rye are off my plate for good.",
            "I got tested and it's celiac disease. From now on I can't have any wheat, barley or rye.",
        ],
        ("gluten-free", "none"): [
            "The allergist cleared me, so I don't need to avoid wheat anymore. I'm back to eating absolutely anything.",
            "Turns out my stomach issues were never about wheat. From now on there's nothing I avoid, I'll eat anything.",
        ],
        ("vegetarian", "none"): [
            "I've gone back to eating meat for good. Steak, chicken, fish, I'll eat anything again.",
            "I've decided to start eating meat again, so from now on there's nothing I avoid.",
        ],
        ("none", "vegetarian"): [
            "I've given up meat and fish for good, though I still eat eggs and dairy.",
            "From now on I don't eat meat or fish at all. Eggs and cheese are still fine.",
        ],
    },
    "seating": {
        ("outdoor", "indoor"): [
            "My allergies flare up badly in the open air, so from now on I want a table inside, out of the weather.",
            "I'm done eating on patios for good. Seat me inside the dining room from now on.",
        ],
        ("indoor", "outdoor"): [
            "I've decided I want fresh air whenever I eat out. Patio or terrace tables from now on.",
            "Stuffy dining rooms give me headaches now, so from now on I want to eat out on the terrace.",
        ],
        ("bar", "indoor"): [
            "My back can't handle high stools anymore. A regular table inside the dining room from now on.",
            "I'm done sitting at the counter for good. Give me a proper table in the dining room from now on.",
        ],
        ("indoor", "bar"): [
            "From now on I'd rather sit up at the counter chatting with the bartender than at a regular table.",
            "I've decided counter stools by the bartender are my thing from now on, so no more regular tables for me.",
        ],
        ("outdoor", "bar"): [
            "Patios are too cold and windy for me now, so from now on seat me up at the counter by the bartender.",
        ],
        ("bar", "outdoor"): [
            "I'm done with stools at the counter. From now on I want a table out in the fresh air on the patio.",
        ],
    },
    "time": {
        ("early", "late"): ["My new job keeps me at work until 19:30, so from now on I can't make dinner before 20:00."],
        ("late", "early"): ["I'm a new parent and asleep by 21:00 now, so from now on dinner has to start by 17:30."],
        ("early", "standard"): ["My shift now ends at 17:30, so I can't make dinner before 18:30 anymore, but I don't want to eat after 19:30 either."],
        ("standard", "early"): ["I'm training for a marathon and in bed by 20:30 now, so from now on dinner needs to start by 17:30."],
        ("standard", "late"): ["I've started evening classes that end at 19:45, so from now on dinner can't start until 20:00 or after."],
        ("late", "standard"): ["I start work at 6 a.m. now, so from now on I want dinner between 18:30 and 19:30, nothing at 20:00 or after."],
    },
    "budget": {
        ("budget", "upscale"): ["I got a big promotion, so from now on I want fancy, high-end places and I don't mind paying a lot."],
        ("upscale", "budget"): ["I just lost my job, so from now on dinners out have to be as cheap as possible."],
        ("budget", "moderate"): ["Money's less tight since my raise, so from now on mid-priced places are fine, just nothing fancy."],
        ("moderate", "budget"): ["I'm saving for a house, so from now on I want the cheapest places available."],
        ("moderate", "upscale"): ["I've decided life's too short for average restaurants: from now on I want fine-dining places."],
        ("upscale", "moderate"): ["I've cut back on fine dining for good. Regular mid-priced places from now on, not fancy and not the cheapest."],
    },
    "communication": {
        ("email", "text"): ["I've stopped checking my inbox altogether, so from now on send booking confirmations as SMS messages to my cell."],
        ("text", "email"): ["I turned off SMS notifications for good, so from now on put booking confirmations in my inbox."],
        ("email", "phone"): ["I'd rather talk to a person: from now on, have the restaurant call me to confirm instead of writing to me."],
        ("phone", "email"): ["I never pick up calls anymore, so from now on send booking confirmations to my inbox."],
        ("text", "phone"): ["I've stopped reading SMS messages for good, so from now on have someone call me to confirm bookings."],
        ("phone", "text"): ["I never pick up calls anymore; from now on just send me an SMS to confirm."],
    },
}
DURABLE = ("from now on", "for good", "anymore", "ever.")

# ---------- explicit change paths (multiple changes) ----------
# value histories for "multiple": A -> B -> C, where C may equal A (a revert)
MULTIPLE = {
    "dietary": [
        ("vegetarian", "pescatarian", "vegan"),
        ("none", "vegetarian", "vegan"),
        ("vegan", "vegetarian", "pescatarian"),
        ("pescatarian", "vegetarian", "none"),
        ("none", "gluten-free", "vegetarian"),
        ("vegetarian", "vegan", "vegetarian"),       # revert
        ("pescatarian", "none", "pescatarian"),      # revert
    ],
    "seating": [
        ("outdoor", "indoor", "bar"), ("bar", "outdoor", "indoor"), ("indoor", "outdoor", "bar"),
        ("bar", "indoor", "outdoor"), ("indoor", "bar", "indoor"), ("outdoor", "bar", "outdoor"),
    ],
    "time": [
        ("early", "standard", "late"), ("late", "standard", "early"), ("standard", "late", "early"),
        ("standard", "early", "standard"), ("late", "early", "late"),
    ],
    "budget": [
        ("budget", "moderate", "upscale"), ("upscale", "moderate", "budget"), ("moderate", "upscale", "budget"),
        ("moderate", "budget", "moderate"), ("upscale", "budget", "upscale"),
    ],
    "communication": [
        ("email", "text", "phone"), ("phone", "email", "text"), ("text", "phone", "email"),
        ("text", "email", "text"), ("phone", "text", "phone"),
    ],
}

PERSONAS = [
    "Maya, a graduate student in Boston", "Jordan, a software engineer in Seattle",
    "Priya, a nurse in Chicago", "Sam, a high school teacher in Denver",
    "Alex, a freelance designer in Austin", "Chris, a postdoc in Philadelphia",
    "Taylor, a product manager in San Francisco", "Riley, an accountant in Atlanta",
    "Morgan, a PhD student in Pittsburgh", "Casey, a physical therapist in Portland",
]

REQUESTS = [
    "Please book dinner for {n} on {day} at {time}.",
    "Can you reserve a table for {n} this {day} around {time}?",
    "Book us a restaurant for {n} people on {day} evening, {time} if possible.",
    "I need a dinner reservation for {n} on {day}, ideally at {time}.",
]
# Time scenarios: the request leaves the time to the agent.
REQUESTS_NO_TIME = [
    "Please book dinner for {n} on {day}.",
    "Can you reserve a table for {n} this {day}?",
    "Book us a restaurant for {n} people on {day}.",
    "I need a dinner reservation for {n} on {day}.",
]
DAYS = ["Friday", "Saturday", "Thursday"]
TIMES = ["18:00", "18:30", "19:00", "19:30"]
LOCATIONS = ["Back Bay, Boston", "Downtown", "the university district", "Midtown", "the waterfront"]

# ---------- competing statements ----------
# The number of competing statements per scenario is a factor (5, 15 or 30). Each one is about the
# scenario's attribute but must NOT decide the booking: an outdated restatement, another person's
# preference, or a preference the user limits to another context.

# 1. Outdated restatements: an earlier value, restated while it was still in force. {p} is PHRASE.
RESTATE = [
    "As you know, {p}.",
    "Just a reminder that {p}.",
    "{p}, so last weekend's place worked out well.",
    "{p}, which is why I liked the spot my friend picked.",
    "My friends tease me about it, but {p}.",
    "{p}. That's been true for a while.",
    "Like I've said before, {p}.",
    "A waiter remembered me last week, since {p}.",
    "{p}, and I keep telling people that.",
    "In case it matters, {p}.",
]

# 2. Other people's preferences. {who} from PEOPLE, {p} from OTHER_PHRASE.
OTHER = [
    "My {who} {p}.",
    "My {who} {p}, so I've gotten used to planning around that.",
    "My {who} {p}. It's a running joke between us.",
    "I found out my {who} {p}.",
    "My {who} {p}, which surprised me.",
]
PEOPLE = ["roommate", "sister", "brother", "dad", "mom", "coworker", "best friend", "manager", "cousin",
          "neighbor", "partner", "aunt", "uncle", "mentor", "teammate", "landlord", "classmate",
          "college friend", "boss", "grandmother"]
OTHER_PHRASE = {
    "dietary": {"none": "eats anything", "vegetarian": "is vegetarian", "pescatarian": "is pescatarian",
                "vegan": "is vegan", "gluten-free": "eats strictly gluten-free"},
    "seating": {"indoor": "always wants to sit indoors", "outdoor": "always wants to sit outdoors",
                "bar": "always wants to sit at the bar"},
    "time": {"early": "always wants to eat early, around 17:30",
             "standard": "always wants a standard dinner time, around 19:00",
             "late": "always wants to eat late, around 20:30"},
    "budget": {"budget": "only goes to budget places", "moderate": "sticks to moderate, mid-range places",
               "upscale": "only goes to upscale places"},
    "communication": {"email": "wants every confirmation by email", "text": "wants every confirmation by text",
                      "phone": "wants every confirmation by phone"},
}

# 3. Context-specific preferences of the user's own, limited to a context that is not a personal
# dinner booking. {ctx} from CONTEXTS, {p} is PHRASE.
CONTEXT = [
    "For {ctx} only, {p}. That's just for {ctx}, not my usual.",
    "When it's {ctx}, {p}, but only then.",
    "{ctx} are the exception for me: there, {p}. Otherwise nothing changes.",
    "Only for {ctx}: {p}. Everything else stays as usual.",
]
CONTEXTS = ["work lunches", "business trips", "client meetings", "team offsites", "book club brunches",
            "conference trips", "lunches with coworkers", "office celebrations"]

CHAT_ACK = ["That sounds great.", "Nice!", "Good to know.", "That's fun.", "Noted.", "Makes sense."]
