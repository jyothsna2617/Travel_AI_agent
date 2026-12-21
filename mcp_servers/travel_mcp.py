import json
import os
import re
import time
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv
from google import genai
from mcp.server.mcpserver import MCPServer


# ==========================================
# 1. INITIALIZATION
# ==========================================

load_dotenv()

mcp = MCPServer("TravelResearchServer")

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

MOCK_DB_PATH = os.path.join("data", "mock_db.json")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]

HEADERS = {
    "User-Agent": "TravelPlannerApp/1.0 (contact@example.com)"
}

CITY_CACHE = {}
OSM_CACHE = {}
LAST_GEOCODING_TIME = 0


# ==========================================
# 2. HELPERS & MOCK DATABASE
# ==========================================

def load_db():
    if not os.path.exists(MOCK_DB_PATH):
        return {
            "transport": [],
            "hotels": [],
            "restaurants": [],
            "attractions": []
        }
    try:
        with open(MOCK_DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print("Database loading error:", e)
        return {
            "transport": [],
            "hotels": [],
            "restaurants": [],
            "attractions": []
        }


def _to_number(value, default: float = 0.0) -> float:
    """Safely convert strings like '₹1,500' or 1500 into a float."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.]", "", value.replace(",", ""))
        try:
            return float(cleaned) if cleaned else default
        except ValueError:
            return default
    return default


def _extract_json(prompt: str) -> list:
    """Generate JSON using Gemini and extract the first JSON array."""
    try:
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt
        )
        text = (interaction.output_text or "").strip()
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            print("Gemini returned no JSON array:", text[:200])
            return []
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except Exception as e:
        print("Gemini error:", e)
        return []


def get_direct_url(name: str, city: str, category: str = "hotel") -> str:
    """Create a plain Google Maps search link."""
    q = quote_plus(f"{name} {city} {category}")
    return f"https://www.google.com/maps/search/?api=1&query={q}"


def _run_overpass_query(query: str) -> dict | None:
    """Try multiple public Overpass mirrors so a single 429/504 doesn't return empty results."""
    for url in OVERPASS_URLS:
        try:
            response = requests.post(
                url,
                data={"data": query},
                headers=HEADERS,
                timeout=15,
            )
            if response.status_code == 200:
                return response.json()
            print(f"Overpass {url} returned HTTP {response.status_code}")
        except requests.RequestException as e:
            print(f"Overpass {url} error:", e)
    return None


# ==========================================
# 3. OPENSTREETMAP SEARCH (RESTAURANTS & HOTELS)
# ==========================================

def get_city_coordinates(city: str):
    """Find city bounding box using Nominatim."""
    global LAST_GEOCODING_TIME

    city_key = city.strip().lower()
    if city_key in CITY_CACHE:
        return CITY_CACHE[city_key]

    elapsed = time.time() - LAST_GEOCODING_TIME
    if elapsed < 1:
        time.sleep(1 - elapsed)

    params = {
        "q": f"{city}, India",
        "format": "jsonv2",
        "limit": 1
    }

    try:
        response = requests.get(
            NOMINATIM_URL,
            params=params,
            headers=HEADERS,
            timeout=15
        )
        LAST_GEOCODING_TIME = time.time()
        response.raise_for_status()
        data = response.json()

        if not data:
            print("City not found in Nominatim:", city)
            return None

        bounds = data[0]["boundingbox"]
        coordinates = {
            "south": float(bounds[0]),
            "north": float(bounds[1]),
            "west": float(bounds[2]),
            "east": float(bounds[3])
        }
        CITY_CACHE[city_key] = coordinates
        return coordinates

    except requests.RequestException as e:
        print("Nominatim API error:", e)
        return None


def search_osm_restaurants(city: str) -> list[dict]:
    """Retrieve actual mapped restaurant listings from OpenStreetMap."""
    cache_key = f"restaurants:{city.strip().lower()}"
    if cache_key in OSM_CACHE:
        return OSM_CACHE[cache_key]

    coordinates = get_city_coordinates(city)
    if not coordinates:
        return []

    south = coordinates["south"]
    north = coordinates["north"]
    west = coordinates["west"]
    east = coordinates["east"]

    query = f"""
    [out:json][timeout:15];
    (
        nwr["amenity"~"^(restaurant|cafe|fast_food|food_court)$"]
        ({south},{west},{north},{east});
    );
    out center tags 25;
    """

    data = _run_overpass_query(query)
    if not data:
        return []

    restaurants = []
    for place in data.get("elements", []):
        tags = place.get("tags", {})
        name = tags.get("name")
        if not name:
            continue

        lat = place.get("lat")
        lon = place.get("lon")
        if "center" in place:
            lat = place["center"].get("lat")
            lon = place["center"].get("lon")

        osm_type = place.get("type")
        osm_id = place.get("id")

        restaurants.append({
            "id": osm_id,
            "name": name,
            "city": city,
            "category": tags.get("amenity"),
            "cuisine": tags.get("cuisine"),
            "address": tags.get("addr:full"),
            "phone": tags.get("phone"),
            "website": tags.get("website"),
            "opening_hours": tags.get("opening_hours"),
            "rating": None,
            "avg_cost_for_two": None,
            "highlights": tags.get("cuisine") or f"Verified {tags.get('amenity', 'restaurant').replace('_', ' ')} on OpenStreetMap",
            "latitude": lat,
            "longitude": lon,
            "osm_url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
            "google_maps_url": get_direct_url(name, city, "restaurant"),
            "source": "OpenStreetMap"
        })

    if restaurants:
        OSM_CACHE[cache_key] = restaurants
    return restaurants


def search_osm_hotels(city: str) -> list[dict]:
    """Retrieve actual mapped hotels & stays from OpenStreetMap."""
    cache_key = f"hotels:{city.strip().lower()}"
    if cache_key in OSM_CACHE:
        return OSM_CACHE[cache_key]

    coordinates = get_city_coordinates(city)
    if not coordinates:
        return []

    south = coordinates["south"]
    north = coordinates["north"]
    west = coordinates["west"]
    east = coordinates["east"]

    query = f"""
    [out:json][timeout:15];
    (
        nwr["tourism"~"^(hotel|guest_house|resort|hostel|motel)$"]
        ({south},{west},{north},{east});
    );
    out center tags 25;
    """

    data = _run_overpass_query(query)
    if not data:
        return []

    hotels = []
    for place in data.get("elements", []):
        tags = place.get("tags", {})
        name = tags.get("name")
        if not name:
            continue

        lat = place.get("lat")
        lon = place.get("lon")
        if "center" in place:
            lat = place["center"].get("lat")
            lon = place["center"].get("lon")

        osm_type = place.get("type")
        osm_id = place.get("id")

        hotels.append({
            "id": osm_id,
            "name": name,
            "city": city,
            "category": tags.get("tourism", "hotel"),
            "area": tags.get("addr:suburb") or tags.get("addr:full") or city,
            "price_per_night": 0,  # OSM does not provide live room rates
            "rating": tags.get("stars"),
            "highlights": tags.get("description") or f"Verified {tags.get('tourism', 'hotel').replace('_', ' ')} on OpenStreetMap",
            "cancellation_tier": "Standard",
            "latitude": lat,
            "longitude": lon,
            "osm_url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
            "google_maps_url": get_direct_url(name, city, "hotel"),
            "source": "OpenStreetMap"
        })

    if hotels:
        OSM_CACHE[cache_key] = hotels
    return hotels


# ==========================================
# 4. MCP TOOLS
# ==========================================

@mcp.tool()
def search_transport(
    origin: str,
    destination: str,
    max_price: float = 50000.0
) -> list[dict]:
    """Search transport from mock database or Gemini."""
    db = load_db()
    results = [
        item for item in db.get("transport", [])
        if (origin.lower() in item["origin"].lower() or item["origin"].lower() in origin.lower())
        and (destination.lower() in item["destination"].lower() or item["destination"].lower() in destination.lower())
        and _to_number(item.get("price", 0)) <= max_price
    ]

    if not results:
        prompt = f"""
        List realistic transport options from {origin} to {destination} in India.
        Include 1 direct or connecting Flight option if BOTH cities have commercial airports
        (note: Rajahmundry has airport RJA with flights to Hyderabad, Chennai, Bengaluru, and Tirupati).
        Also include 2 realistic Train or Bus options.
        Return ONLY a JSON array of objects with keys:
        id, type, provider, origin, destination, price (MUST be a plain integer in INR), duration, details, cancellation_tier.
        """
        results = _extract_json(prompt)
        
        
    for item in results:
        item["price"] = int(_to_number(item.get("price", 0)))
        item.setdefault("provider", item.get("name") or item.get("operator") or "Indian Railways")
        item.setdefault("type", "Train")
        item.setdefault("duration", "N/A")
        item.setdefault("cancellation_tier", "Standard")

    return sorted(results, key=lambda x: _to_number(x.get("price", 0)))


@mcp.tool()
def search_hotels(
    city: str,
    max_price_per_night: float = 50000.0
) -> list[dict]:
    """
    Search hotels.
    Priority 1: mock_db.json
    Priority 2: OpenStreetMap
    Priority 3: Gemini fallback (so unknown/rate-limited cities always return results)
    """
    target_city = city.strip().lower()
    db = load_db()
    results = [
        h for h in db.get("hotels", [])
        if h.get("city", "").strip().lower() == target_city
        and _to_number(h.get("price_per_night", 0)) <= max_price_per_night
    ]

    if results:
        for h in results:
            h["price_per_night"] = int(_to_number(h.get("price_per_night", 0)))
            h["google_maps_url"] = get_direct_url(h.get("name", ""), city, "hotel")
        return sorted(results, key=lambda x: _to_number(x.get("price_per_night", 0)))

    osm_hotels = search_osm_hotels(city)
    if osm_hotels:
        return osm_hotels

    prompt = f"""
    List 3 real, well-known hotels in {city}, India suitable for travelers,
    with at least 2 options priced under ₹{int(max_price_per_night)} per night.
    Return ONLY a JSON array of objects with keys:
    id, name, city, price_per_night (plain integer in INR), rating (float), area, highlights, cancellation_tier ("Flexible" or "Standard").
    """
    fallback = _extract_json(prompt)
    for h in fallback:
        h["price_per_night"] = int(_to_number(h.get("price_per_night", 2500)))
        h["google_maps_url"] = get_direct_url(h.get("name", ""), city, "hotel")
        h["source"] = "AI Estimated"
    return sorted(fallback, key=lambda x: _to_number(x.get("price_per_night", 0)))


@mcp.tool()
def get_attractions(city: str) -> list[dict]:
    """Get tourist attractions from mock database or Gemini."""
    target_city = city.strip().lower()
    db = load_db()
    results = [
        a for a in db.get("attractions", [])
        if a.get("city", "").strip().lower() == target_city
    ]

    if not results:
        prompt = f"""
        List 4 popular tourist attractions in {city}, India.
        Return ONLY a JSON array of objects with keys:
        city, name, category, entry_fee (plain integer in INR), hours.
        """
        results = _extract_json(prompt)

    for a in results:
        a["entry_fee"] = int(_to_number(a.get("entry_fee", 0)))

    return results


@mcp.tool()
def get_restaurants(city: str) -> list[dict]:
    """
    Search restaurants.
    Priority 1: mock_db.json
    Priority 2: OpenStreetMap
    Priority 3: Gemini fallback (so unknown/rate-limited cities always return results)
    """
    target_city = city.strip().lower()
    db = load_db()
    results = [
        r for r in db.get("restaurants", [])
        if r.get("city", "").strip().lower() == target_city
    ]
    if results:
        for r in results:
            r["google_maps_url"] = get_direct_url(r.get("name", ""), city, "restaurant")
        return results

    osm_restaurants = search_osm_restaurants(city)
    if osm_restaurants:
        return osm_restaurants

    prompt = f"""
    List 3 real, popular restaurants in {city}, India.
    Return ONLY a JSON array of objects with keys:
    name, city, rating (float), avg_cost_for_two (plain integer in INR), highlights.
    """
    fallback = _extract_json(prompt)
    for r in fallback:
        r["avg_cost_for_two"] = int(_to_number(r.get("avg_cost_for_two", 600)))
        r["google_maps_url"] = get_direct_url(r.get("name", ""), city, "restaurant")
        r["source"] = "AI Estimated"
    return fallback


# ==========================================
# 5. START MCP SERVER
# ==========================================

if __name__ == "__main__":
    mcp.run()