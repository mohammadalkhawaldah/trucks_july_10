from api_client import issue_token, send_fixed_location_event

def main():
    token = issue_token()
    print("Token:", token)

    payload = {
        "facility_name": "Abu Dhabi Transfer Station - Mussafah",
        "event_type": "ARRIVAL",
        "date_time": "2026-03-27T08:15:00Z",
        "vehicle_plate_number": "AUH-12345",
        "load_estimate": "12 tons",
        "is_violation": False,
        "violation_video": "",
        "waste_composition": [
            {"type": "MSW", "confidence": 0.92, "percentage": 75},
            {"type": "C&D", "confidence": 0.71, "percentage": 25}
        ],
        "coordinates": {"latitude": 24.3720, "longitude": 54.5200}
    }

    result = send_fixed_location_event(token, payload)
    print("API response:", result)

if __name__ == "__main__":
    main()
