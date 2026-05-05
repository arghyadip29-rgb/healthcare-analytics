"""
generate_synthetic_data.py
Generates realistic synthetic datasets mirroring official Indian public-health
data sources (NHM, MoHFW, Census 2011).

Outputs (data/raw/):
  phc_facilities.csv     – 25,000 PHC records
  population_data.csv    – district-level census data
  district_metadata.csv  – district→state mapping
"""

import os
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

# State → districts mapping (abbreviated for brevity; covers all 29 major states)
STATES_DISTRICTS = {
    "Uttar Pradesh": [
        "Agra","Aligarh","Allahabad","Ambedkar Nagar","Amethi","Amroha","Auraiya",
        "Azamgarh","Baghpat","Bahraich","Ballia","Balrampur","Banda","Barabanki",
        "Bareilly","Basti","Bijnor","Budaun","Bulandshahr","Chandauli","Chitrakoot",
        "Deoria","Etah","Etawah","Faizabad","Farrukhabad","Fatehpur","Firozabad",
        "Gautam Buddha Nagar","Ghaziabad","Ghazipur","Gonda","Gorakhpur","Hamirpur",
        "Hapur","Hardoi","Hathras","Jalaun","Jaunpur","Jhansi","Kannauj",
        "Kanpur Dehat","Kanpur Nagar","Kasganj","Kaushambi","Kushinagar",
        "Lakhimpur Kheri","Lalitpur","Lucknow","Maharajganj","Mahoba","Mainpuri",
        "Mathura","Mau","Meerut","Mirzapur","Moradabad","Muzaffarnagar","Pilibhit",
        "Pratapgarh","Raebareli","Rampur","Saharanpur","Sambhal","Sant Kabir Nagar",
        "Shahjahanpur","Shravasti","Siddharthnagar","Sitapur","Sonbhadra","Sultanpur",
        "Unnao","Varanasi",
    ],
    "Maharashtra": [
        "Ahmednagar","Akola","Amravati","Aurangabad","Beed","Bhandara","Buldhana",
        "Chandrapur","Dhule","Gadchiroli","Gondia","Hingoli","Jalgaon","Jalna",
        "Kolhapur","Latur","Mumbai City","Mumbai Suburban","Nagpur","Nanded",
        "Nandurbar","Nashik","Osmanabad","Palghar","Parbhani","Pune","Raigad",
        "Ratnagiri","Sangli","Satara","Sindhudurg","Solapur","Thane","Wardha",
        "Washim","Yavatmal",
    ],
    "Bihar": [
        "Araria","Arwal","Aurangabad","Banka","Begusarai","Bhagalpur","Bhojpur",
        "Buxar","Darbhanga","East Champaran","Gaya","Gopalganj","Jamui","Jehanabad",
        "Kaimur","Katihar","Khagaria","Kishanganj","Lakhisarai","Madhepura",
        "Madhubani","Munger","Muzaffarpur","Nalanda","Nawada","Patna","Purnia",
        "Rohtas","Saharsa","Samastipur","Saran","Sheikhpura","Sheohar","Sitamarhi",
        "Siwan","Supaul","Vaishali","West Champaran",
    ],
    "Rajasthan": [
        "Ajmer","Alwar","Banswara","Baran","Barmer","Bharatpur","Bhilwara","Bikaner",
        "Bundi","Chittorgarh","Churu","Dausa","Dholpur","Dungarpur","Hanumangarh",
        "Jaipur","Jaisalmer","Jalore","Jhalawar","Jhunjhunu","Jodhpur","Karauli",
        "Kota","Nagaur","Pali","Pratapgarh","Rajsamand","Sawai Madhopur","Sikar",
        "Sirohi","Sri Ganganagar","Tonk","Udaipur",
    ],
    "Madhya Pradesh": [
        "Agar Malwa","Alirajpur","Anuppur","Ashoknagar","Balaghat","Barwani","Betul",
        "Bhind","Bhopal","Burhanpur","Chhatarpur","Chhindwara","Damoh","Datia",
        "Dewas","Dhar","Dindori","Guna","Gwalior","Harda","Hoshangabad","Indore",
        "Jabalpur","Jhabua","Katni","Khandwa","Khargone","Mandla","Mandsaur",
        "Morena","Narsinghpur","Neemuch","Panna","Raisen","Rajgarh","Ratlam",
        "Rewa","Sagar","Satna","Sehore","Seoni","Shahdol","Shajapur","Sheopur",
        "Shivpuri","Sidhi","Singrauli","Tikamgarh","Ujjain","Umaria","Vidisha",
    ],
    "Tamil Nadu": [
        "Ariyalur","Chennai","Coimbatore","Cuddalore","Dharmapuri","Dindigul","Erode",
        "Kallakurichi","Kanchipuram","Kanyakumari","Karur","Krishnagiri","Madurai",
        "Mayiladuthurai","Nagapattinam","Namakkal","Nilgiris","Perambalur",
        "Pudukkottai","Ramanathapuram","Ranipet","Salem","Sivaganga","Tenkasi",
        "Thanjavur","Theni","Thoothukudi","Tiruchirappalli","Tirunelveli",
        "Tiruppur","Tiruvallur","Tiruvannamalai","Tiruvarur","Vellore",
        "Viluppuram","Virudhunagar",
    ],
    "Gujarat": [
        "Ahmedabad","Amreli","Anand","Aravalli","Banaskantha","Bharuch","Bhavnagar",
        "Botad","Chhota Udaipur","Dahod","Dang","Gandhinagar","Gir Somnath",
        "Jamnagar","Junagadh","Kheda","Kutch","Mahisagar","Mehsana","Morbi",
        "Narmada","Navsari","Panchmahal","Patan","Porbandar","Rajkot","Sabarkantha",
        "Surat","Surendranagar","Tapi","Vadodara","Valsad",
    ],
    "Karnataka": [
        "Bagalkot","Ballari","Belagavi","Bengaluru Rural","Bengaluru Urban","Bidar",
        "Chamarajanagar","Chikballapur","Chikkamagaluru","Chitradurga",
        "Dakshina Kannada","Davanagere","Dharwad","Gadag","Hassan","Haveri",
        "Kalaburagi","Kodagu","Kolar","Koppal","Mandya","Mysuru","Raichur",
        "Ramanagara","Shivamogga","Tumakuru","Udupi","Uttara Kannada","Vijayapura","Yadgir",
    ],
    "West Bengal": [
        "Alipurduar","Bankura","Birbhum","Cooch Behar","Dakshin Dinajpur","Darjeeling",
        "Hooghly","Howrah","Jalpaiguri","Jhargram","Kalimpong","Kolkata","Maldah",
        "Murshidabad","Nadia","North 24 Parganas","Paschim Bardhaman","Paschim Medinipur",
        "Purba Bardhaman","Purba Medinipur","Purulia","South 24 Parganas","Uttar Dinajpur",
    ],
    "Andhra Pradesh": [
        "Anakapalli","Ananthapuramu","Annamayya","Bapatla","Chittoor","East Godavari",
        "Eluru","Guntur","Kadapa","Kakinada","Krishna","Kurnool","Nandyal","NTR",
        "Palnadu","Prakasam","Sri Potti Sriramulu Nellore","Srikakulam","Tirupati",
        "Visakhapatnam","Vizianagaram","West Godavari",
    ],
    "Telangana": [
        "Adilabad","Bhadradri Kothagudem","Hanumakonda","Hyderabad","Jagitial","Jangaon",
        "Jayashankar Bhupalpally","Jogulamba Gadwal","Kamareddy","Karimnagar",
        "Khammam","Kumuram Bheem","Mahabubabad","Mahbubnagar","Mancherial","Medak",
        "Medchal Malkajgiri","Mulugu","Nagarkurnool","Nalgonda","Narayanpet","Nirmal",
        "Nizamabad","Peddapalli","Rajanna Sircilla","Rangareddy","Sangareddy",
        "Siddipet","Suryapet","Vikarabad","Wanaparthy","Warangal Rural",
        "Warangal Urban","Yadadri Bhuvanagiri",
    ],
    "Odisha": [
        "Angul","Balangir","Balasore","Bargarh","Bhadrak","Boudh","Cuttack","Deogarh",
        "Dhenkanal","Gajapati","Ganjam","Jagatsinghpur","Jajpur","Jharsuguda",
        "Kalahandi","Kandhamal","Kendrapara","Kendujhar","Khordha","Koraput",
        "Malkangiri","Mayurbhanj","Nabarangpur","Nayagarh","Nuapada","Puri",
        "Rayagada","Sambalpur","Subarnapur","Sundargarh",
    ],
    "Punjab": [
        "Amritsar","Barnala","Bathinda","Faridkot","Fatehgarh Sahib","Fazilka",
        "Ferozepur","Gurdaspur","Hoshiarpur","Jalandhar","Kapurthala","Ludhiana",
        "Mansa","Moga","Muktsar","Nawanshahr","Pathankot","Patiala","Rupnagar",
        "Sahibzada Ajit Singh Nagar","Sangrur","Tarn Taran",
    ],
    "Haryana": [
        "Ambala","Bhiwani","Charkhi Dadri","Faridabad","Fatehabad","Gurugram","Hisar",
        "Jhajjar","Jind","Kaithal","Karnal","Kurukshetra","Mahendragarh","Nuh",
        "Palwal","Panchkula","Panipat","Rewari","Rohtak","Sirsa","Sonipat","Yamunanagar",
    ],
    "Jharkhand": [
        "Bokaro","Chatra","Deoghar","Dhanbad","Dumka","East Singhbhum","Garhwa",
        "Giridih","Godda","Gumla","Hazaribagh","Jamtara","Khunti","Koderma",
        "Latehar","Lohardaga","Pakur","Palamu","Ramgarh","Ranchi","Sahibganj",
        "Seraikela Kharsawan","Simdega","West Singhbhum",
    ],
    "Chhattisgarh": [
        "Balod","Baloda Bazar","Balrampur","Bastar","Bemetara","Bijapur","Bilaspur",
        "Dantewada","Dhamtari","Durg","Gariaband","Janjgir Champa","Jashpur",
        "Kabirdham","Kanker","Kondagaon","Korba","Koriya","Mahasamund","Mungeli",
        "Narayanpur","Raigarh","Raipur","Rajnandgaon","Sukma","Surajpur","Surguja",
    ],
    "Assam": [
        "Bajali","Baksa","Barpeta","Biswanath","Bongaigaon","Cachar","Charaideo",
        "Chirang","Darrang","Dhemaji","Dhubri","Dibrugarh","Dima Hasao","Goalpara",
        "Golaghat","Hailakandi","Hojai","Jorhat","Kamrup","Kamrup Metropolitan",
        "Karbi Anglong","Karimganj","Kokrajhar","Lakhimpur","Majuli","Morigaon",
        "Nagaon","Nalbari","Sivasagar","Sonitpur","Tinsukia","Udalguri",
        "West Karbi Anglong",
    ],
    "Kerala": [
        "Alappuzha","Ernakulam","Idukki","Kannur","Kasaragod","Kollam","Kottayam",
        "Kozhikode","Malappuram","Palakkad","Pathanamthitta","Thiruvananthapuram",
        "Thrissur","Wayanad",
    ],
    "Himachal Pradesh": [
        "Bilaspur","Chamba","Hamirpur","Kangra","Kinnaur","Kullu","Lahaul Spiti",
        "Mandi","Shimla","Sirmaur","Solan","Una",
    ],
    "Uttarakhand": [
        "Almora","Bageshwar","Chamoli","Champawat","Dehradun","Haridwar","Nainital",
        "Pauri Garhwal","Pithoragarh","Rudraprayag","Tehri Garhwal","Udham Singh Nagar",
        "Uttarkashi",
    ],
    "Goa": ["North Goa","South Goa"],
    "Tripura": [
        "Dhalai","Gomati","Khowai","North Tripura","Sepahijala","South Tripura",
        "Unakoti","West Tripura",
    ],
    "Meghalaya": [
        "East Garo Hills","East Jaintia Hills","East Khasi Hills","Ri Bhoi",
        "South Garo Hills","West Garo Hills","West Jaintia Hills","West Khasi Hills",
    ],
    "Manipur": [
        "Bishnupur","Chandel","Churachandpur","Imphal East","Imphal West","Jiribam",
        "Kakching","Kangpokpi","Senapati","Tamenglong","Thoubal","Ukhrul",
    ],
    "Nagaland": [
        "Dimapur","Kiphire","Kohima","Longleng","Mokokchung","Mon","Peren","Phek",
        "Tuensang","Wokha","Zunheboto",
    ],
    "Arunachal Pradesh": [
        "Anjaw","Changlang","Dibang Valley","East Kameng","East Siang","Kamle",
        "Kra Daadi","Kurung Kumey","Lohit","Longding","Lower Dibang Valley",
        "Lower Siang","Lower Subansiri","Namsai","Papum Pare","Tawang","Tirap",
        "Upper Siang","Upper Subansiri","West Kameng","West Siang",
    ],
    "Mizoram": [
        "Aizawl","Champhai","Hnahthial","Khawzawl","Kolasib","Lawngtlai","Lunglei",
        "Mamit","Saiha","Saitual","Serchhip",
    ],
    "Sikkim": ["East Sikkim","North Sikkim","South Sikkim","West Sikkim"],
    "Jammu and Kashmir": [
        "Anantnag","Bandipora","Baramulla","Budgam","Doda","Ganderbal","Jammu",
        "Kathua","Kishtwar","Kulgam","Kupwara","Poonch","Pulwama","Rajouri",
        "Ramban","Reasi","Samba","Shopian","Srinagar","Udhampur",
    ],
}

STATE_CENTROIDS = {
    "Uttar Pradesh": (26.8, 80.9), "Maharashtra": (19.7, 75.7),
    "Bihar": (25.9, 85.1), "Rajasthan": (27.0, 74.2),
    "Madhya Pradesh": (23.5, 77.6), "Tamil Nadu": (11.1, 78.7),
    "Gujarat": (22.3, 71.2), "Karnataka": (15.3, 75.7),
    "West Bengal": (22.9, 87.9), "Andhra Pradesh": (15.9, 79.7),
    "Telangana": (17.4, 78.5), "Odisha": (20.9, 85.1),
    "Punjab": (31.1, 75.3), "Haryana": (29.1, 76.1),
    "Jharkhand": (23.6, 85.3), "Chhattisgarh": (21.3, 81.9),
    "Assam": (26.2, 92.9), "Kerala": (10.5, 76.2),
    "Himachal Pradesh": (32.1, 77.2), "Uttarakhand": (30.1, 79.3),
    "Goa": (15.3, 74.0), "Tripura": (23.9, 91.9),
    "Meghalaya": (25.5, 91.4), "Manipur": (24.7, 93.9),
    "Nagaland": (26.2, 94.6), "Arunachal Pradesh": (28.2, 94.7),
    "Mizoram": (23.2, 92.9), "Sikkim": (27.5, 88.5),
    "Jammu and Kashmir": (33.8, 76.6),
}

STATE_POP_PARAMS = {
    "Uttar Pradesh": (3_500_000, 1_500_000), "Maharashtra": (3_000_000, 1_200_000),
    "Bihar": (3_000_000, 1_100_000), "Rajasthan": (2_000_000, 900_000),
    "Madhya Pradesh": (1_800_000, 800_000), "Tamil Nadu": (2_200_000, 800_000),
    "Gujarat": (2_000_000, 700_000), "Karnataka": (2_200_000, 900_000),
    "West Bengal": (3_500_000, 1_200_000), "Andhra Pradesh": (1_800_000, 700_000),
    "Telangana": (1_500_000, 600_000), "Odisha": (1_200_000, 500_000),
    "Punjab": (1_300_000, 400_000), "Haryana": (1_100_000, 400_000),
    "Jharkhand": (1_200_000, 500_000), "Chhattisgarh": (900_000, 400_000),
    "Assam": (1_000_000, 400_000), "Kerala": (1_200_000, 300_000),
    "Himachal Pradesh": (500_000, 150_000), "Uttarakhand": (600_000, 200_000),
    "Goa": (750_000, 50_000), "Tripura": (500_000, 150_000),
    "Meghalaya": (300_000, 100_000), "Manipur": (250_000, 80_000),
    "Nagaland": (200_000, 60_000), "Arunachal Pradesh": (100_000, 40_000),
    "Mizoram": (100_000, 30_000), "Sikkim": (120_000, 30_000),
    "Jammu and Kashmir": (600_000, 200_000),
}

POOR_STATES = {
    "Bihar", "Uttar Pradesh", "Rajasthan", "Jharkhand",
    "Chhattisgarh", "Odisha", "Nagaland", "Manipur",
}


def build_district_table() -> pd.DataFrame:
    """Build a flat DataFrame of all districts with unique codes."""
    rows = []
    code = 1
    for state, districts in STATES_DISTRICTS.items():
        for d in districts:
            rows.append({
                "state_name": state,
                "district_name": d,
                "district_code": f"D{code:04d}",
            })
            code += 1
    return pd.DataFrame(rows)


def generate_population_data(district_df: pd.DataFrame) -> pd.DataFrame:
    """Generate district-level population census data."""
    rows = []
    for _, row in district_df.iterrows():
        state = row["state_name"]
        mu, sigma = STATE_POP_PARAMS.get(state, (800_000, 300_000))
        pop = max(50_000, int(rng.normal(mu, sigma)))
        rural_frac = rng.uniform(0.45, 0.92)
        area = max(500, int(rng.normal(5_000, 3_000)))
        rows.append({
            "district_code": row["district_code"],
            "state_name": state,
            "district_name": row["district_name"],
            "total_population": pop,
            "rural_population": int(pop * rural_frac),
            "area_sq_km": area,
            "population_density": round(pop / area, 2),
        })
    return pd.DataFrame(rows)


def generate_phc_facilities(district_df: pd.DataFrame, n_phc: int = 25_000) -> pd.DataFrame:
    """Generate PHC-level facility records with realistic infrastructure variation."""
    total_districts = len(district_df)
    # Distribute PHCs roughly equally with jitter
    district_phc_count = {
        code: max(1, int(n_phc / total_districts * rng.uniform(0.5, 1.8)))
        for code in district_df["district_code"]
    }
    # Rescale to hit target
    total_now = sum(district_phc_count.values())
    district_phc_count = {
        k: max(1, int(v * n_phc / total_now))
        for k, v in district_phc_count.items()
    }

    rows = []
    phc_id = 1
    dist_lookup = district_df.set_index("district_code")

    for dist_code, count in district_phc_count.items():
        state = dist_lookup.loc[dist_code, "state_name"]
        district = dist_lookup.loc[dist_code, "district_name"]
        poor = state in POOR_STATES
        base_prob = 0.42 if poor else 0.68
        doc_mu = 1.1 if poor else 2.7
        lat_mu, lon_mu = STATE_CENTROIDS.get(state, (22.0, 78.0))

        for _ in range(count):
            lat = lat_mu + rng.normal(0, 1.5)
            lon = lon_mu + rng.normal(0, 1.5)
            doctors = max(0, int(rng.poisson(doc_mu)))
            nurses = max(1, int(rng.poisson(doc_mu * 2)))
            rows.append({
                "phc_id": f"PHC{phc_id:06d}",
                "state_name": state,
                "district_code": dist_code,
                "district_name": district,
                "block_name": f"Block_{rng.integers(1, 20)}",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "doctors_available": doctors,
                "nurses_available": nurses,
                "has_lab": int(rng.random() < base_prob + 0.10),
                "has_xray": int(rng.random() < base_prob - 0.05),
                "has_bp_machine": int(rng.random() < base_prob + 0.20),
                "has_weighing_scale": int(rng.random() < base_prob + 0.25),
                "has_refrigerator": int(rng.random() < base_prob + 0.15),
                "has_medicines": int(rng.random() < base_prob + 0.10),
                "has_operation_theatre": int(rng.random() < base_prob - 0.20),
                "has_delivery_room": int(rng.random() < base_prob + 0.05),
                "has_24x7_service": int(rng.random() < base_prob - 0.10),
                "has_emergency": int(rng.random() < base_prob - 0.15),
            })
            phc_id += 1

    return pd.DataFrame(rows)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
    os.makedirs(out_dir, exist_ok=True)

    print("Building district master table …")
    district_df = build_district_table()
    district_df.to_csv(os.path.join(out_dir, "district_metadata.csv"), index=False)
    print(f"  {len(district_df)} districts | {district_df['state_name'].nunique()} states")

    print("Generating population data …")
    pop_df = generate_population_data(district_df)
    pop_df.to_csv(os.path.join(out_dir, "population_data.csv"), index=False)
    print(f"  {len(pop_df)} district population records")

    print("Generating PHC facility records …")
    phc_df = generate_phc_facilities(district_df, n_phc=25_000)
    phc_df.to_csv(os.path.join(out_dir, "phc_facilities.csv"), index=False)
    print(f"  {len(phc_df)} PHC records")

    print("\nSynthetic data saved to data/raw/")


if __name__ == "__main__":
    main()
