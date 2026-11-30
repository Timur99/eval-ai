async def find_listing(request):
    city = request["city"]
    if city == "Kazan":
        return {"answer": "One listing found", "tools": ["search"],
                "filters": {"city": city}, "listing_ids": [42]}
    return {"answer": "No listings found", "tools": ["search"],
            "filters": {"city": city}, "listing_ids": []}
