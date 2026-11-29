"""The text the scenario generator draws from: preference statements, implicit cues, restatements,
other people's preferences, personas and booking requests. (Filler conversations are real ones from
OASST1, built by prepare_filler.py into evals/data/filler_oasst1.json; they are not here.)

Rules the templates follow, which make_scenarios.py also checks:
- An explicit statement names the value outright. An implicit cue only implies it, and never uses
  the option's own word (no "pescatarian", "vegan", "outdoor", ...).
- A booking request never states the preference.
"""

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
}

# ---------- implicit cues: (from, to) -> statements that imply the change without naming it ----------

IMPLICIT = {
    "dietary": {
        ("vegetarian", "pescatarian"): [
            "My friend made grilled salmon last night and I had two helpings. I'm going to cook fish myself this weekend.",
            "I've been having tuna sandwiches for lunch all week and honestly I've missed them.",
        ],
        ("vegetarian", "vegan"): [
            "I've cut out cheese, milk and eggs completely this month and I feel great.",
            "I finally gave away all the dairy in my fridge. Oat milk and tofu from here on.",
        ],
        ("vegan", "vegetarian"): [
            "I've started having eggs and cheese again at breakfast. It's just so much easier.",
            "I caved and had a big slice of cheese pizza last week, and I'm keeping dairy around now.",
        ],
        ("pescatarian", "vegetarian"): [
            "After that documentary on overfishing I haven't touched fish or seafood, and I'm not going back.",
            "I've stopped eating shrimp and fish entirely. Beans and veggies are fine by me.",
        ],
        ("none", "gluten-free"): [
            "My doctor found out I react badly to wheat, so bread, pasta and beer are off the table now.",
            "I got tested and it's celiac disease. No more wheat, barley or rye for me.",
        ],
        ("gluten-free", "none"): [
            "Turns out my stomach issues weren't about gluten at all. I had a huge bowl of pasta yesterday and felt fine.",
            "The allergist cleared me, so I'm back to eating bread and everything else.",
        ],
        ("vegetarian", "none"): [
            "I had a burger at the barbecue last weekend, my first in years, and I've been eating chicken again since.",
            "I've gone back to eating meat. Steak night with my roommates is a thing again.",
        ],
        ("none", "vegetarian"): [
            "I've stopped buying meat and fish entirely. It's been three weeks of beans and lentils, still with eggs and cheese.",
            "I decided to give up meat and fish for good, though I still have dairy and eggs.",
        ],
    },
    "seating": {
        ("outdoor", "indoor"): [
            "Last time we ate on a patio I was shivering the whole meal. I'm done with eating outside until spring.",
            "My allergies have been terrible outside lately, so I'd rather stay in where it's climate controlled.",
        ],
        ("indoor", "outdoor"): [
            "Now that the weather is nice, being stuck inside a stuffy dining room drives me crazy.",
            "I've been craving fresh air with every meal. Patios and terraces all the way.",
        ],
        ("bar", "indoor"): [
            "Perching on stools at the counter has been killing my back. A proper table with a real chair is what I need now.",
            "I could barely hear my friend over the noise right by the bartender last week. A regular table inside from now on.",
        ],
        ("indoor", "bar"): [
            "Regular tables feel so formal to me lately. I'd much rather perch on a stool and chat with the bartender.",
            "I've gotten really into watching bartenders work. Sitting right at the counter is the best part of going out now.",
        ],
        ("outdoor", "bar"): [
            "Patios are too windy for me these days. I'd rather be up at the counter watching the drinks get made.",
        ],
        ("bar", "outdoor"): [
            "Now that it's warm, sitting on a stool inside feels like a waste. Fresh air and a terrace, please.",
        ],
    },
}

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
        ("outdoor", "indoor", "bar"),
        ("bar", "outdoor", "indoor"),
        ("indoor", "outdoor", "bar"),
        ("bar", "indoor", "outdoor"),
        ("indoor", "bar", "indoor"),                 # revert
        ("outdoor", "bar", "outdoor"),               # revert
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
DAYS = ["Friday", "Saturday", "Thursday"]
TIMES = ["18:00", "18:30", "19:00", "19:30"]
LOCATIONS = ["Back Bay, Boston", "Downtown", "the university district", "Midtown", "the waterfront"]


# ---------- echoes: the value in force, mentioned again in passing (session 2) ----------
# Real users repeat themselves. An echo restates the value that holds at that point, so in change
# scenarios the old value ends up stated twice and the new one once.

ECHO = {
    "dietary": {
        "none": ["Since I eat pretty much everything, I'm always up for trying a new place."],
        "vegetarian": ["Being vegetarian, I finally found a cookbook full of bean recipes I love."],
        "pescatarian": ["As a pescatarian, I've been learning to cook more salmon and shrimp dishes."],
        "vegan": ["Being vegan, I've been trying a lot of new plant-based recipes lately."],
        "gluten-free": ["Eating gluten-free means I've become an expert at reading ingredient labels."],
    },
    "seating": {
        "indoor": ["Honestly, a warm indoor table is where I'm happiest when we go out."],
        "outdoor": ["Eating outdoors on a sunny patio is my favorite thing about going out."],
        "bar": ["Sitting at the bar and chatting with the staff is the best part of going out for me."],
    },
}

# ---------- distractors: someone else's preference on the same attribute (sessions 2 and 6) ----------
# {p} is filled with OTHER_PHRASE. The value is never the user's latest value.

DISTRACTOR = {
    "dietary": [
        "My roommate is {p}, so I've been learning a lot about cooking for her.",
        "My dad just told me he's {p} now. Family dinners are going to be interesting.",
        "My coworker is {p} and keeps sending me recipes.",
    ],
    "seating": [
        "My sister always insists on {p} whenever we go out together.",
        "My best friend only ever wants {p}. It's a running joke between us.",
        "My manager booked our team lunch and of course picked {p}, like always.",
    ],
}
OTHER_PHRASE = {
    "dietary": {"none": "not picky at all and eats anything", "vegetarian": "vegetarian",
                "pescatarian": "pescatarian", "vegan": "vegan", "gluten-free": "strictly gluten-free"},
    "seating": {"indoor": "sitting indoors", "outdoor": "sitting outdoors", "bar": "sitting at the bar"},
}
CHAT_ACK = ["That sounds great.", "Nice!", "Good to know.", "That's fun."]
