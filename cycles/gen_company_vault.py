"""
gen_company_vault.py -- populate the vault with curated CURATED-ACCURATE company notes (stable facts
only: founded year, founders, HQ, industry, what they do, famous products). No volatile fields
(CEO/revenue/stock) -- those go stale. Real reference knowledge so chunk-RAG can answer general
"what/when/who/where" questions about major companies.

Facts are hand-curated from well-known, stable public history (cutoff ~2025). Writes to
rion_memory/03-Knowledge/companies/ (delete that folder to revert). Re-index after:
  python run_vault_indexer.py --vault rion_memory --output data/vault_index.pt
"""
import os
import re

# (name, industry, founded, founders, headquarters, description, known_for)
COMPANIES = [
    ("Apple", "Consumer electronics & software", 1976, "Steve Jobs, Steve Wozniak, and Ronald Wayne",
     "Cupertino, California, USA", "Designs consumer electronics, software, and online services.",
     "iPhone, iPad, Mac, Apple Watch, iOS, and macOS"),
    ("Microsoft", "Software & cloud computing", 1975, "Bill Gates and Paul Allen", "Redmond, Washington, USA",
     "Develops software, cloud services, and hardware.", "Windows, Microsoft Office, Azure, and Xbox"),
    ("Alphabet (Google)", "Internet & technology", 1998, "Larry Page and Sergey Brin",
     "Mountain View, California, USA",
     "Google is the core subsidiary of holding company Alphabet, formed in 2015.",
     "Google Search, Android, Chrome, YouTube, Gmail, and Google Cloud"),
    ("Amazon", "E-commerce & cloud computing", 1994, "Jeff Bezos", "Seattle, Washington, USA",
     "Operates the largest online marketplace and the leading cloud platform.",
     "Amazon.com, AWS, Kindle, Alexa, and Prime"),
    ("Meta Platforms (Facebook)", "Social media & technology", 2004,
     "Mark Zuckerberg, Eduardo Saverin, Dustin Moskovitz, and Chris Hughes", "Menlo Park, California, USA",
     "Runs the largest family of social networking apps; renamed Meta in 2021.",
     "Facebook, Instagram, WhatsApp, Messenger, and Quest VR"),
    ("Nvidia", "Semiconductors", 1993, "Jensen Huang, Chris Malachowsky, and Curtis Priem",
     "Santa Clara, California, USA", "Designs graphics processors and AI computing hardware and software.",
     "GeForce GPUs, CUDA, and data-center AI accelerators"),
    ("Intel", "Semiconductors", 1968, "Gordon Moore and Robert Noyce", "Santa Clara, California, USA",
     "Designs and manufactures microprocessors and chips.", "Core and Xeon processors"),
    ("IBM", "Information technology & consulting", 1911, "Charles Flint (as CTR; renamed IBM in 1924)",
     "Armonk, New York, USA", "Provides enterprise hardware, software, cloud, and consulting.",
     "mainframes, Watson, and Red Hat"),
    ("Oracle", "Enterprise software", 1977, "Larry Ellison, Bob Miner, and Ed Oates", "Austin, Texas, USA",
     "Sells database software, cloud, and enterprise applications.", "Oracle Database and Oracle Cloud"),
    ("Adobe", "Software", 1982, "John Warnock and Charles Geschke", "San Jose, California, USA",
     "Makes creative, document, and marketing software.", "Photoshop, Acrobat/PDF, and Creative Cloud"),
    ("Salesforce", "Enterprise software (CRM)", 1999, "Marc Benioff and Parker Harris",
     "San Francisco, California, USA", "Provides cloud-based customer relationship management software.",
     "Salesforce CRM and Slack"),
    ("Netflix", "Streaming & entertainment", 1997, "Reed Hastings and Marc Randolph",
     "Los Gatos, California, USA", "Operates a subscription streaming service and produces original content.",
     "the Netflix streaming platform"),
    ("Tesla", "Electric vehicles & energy", 2003, "Martin Eberhard and Marc Tarpenning (Elon Musk joined 2004)",
     "Austin, Texas, USA", "Makes electric vehicles, batteries, and solar energy products.",
     "Model S, Model 3, Model X, and Model Y"),
    ("SpaceX", "Aerospace", 2002, "Elon Musk", "Hawthorne, California, USA",
     "Designs and launches rockets and spacecraft.", "Falcon 9, Dragon, Starship, and Starlink"),
    ("OpenAI", "Artificial intelligence", 2015,
     "Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, and others", "San Francisco, California, USA",
     "Researches and deploys artificial intelligence systems.", "ChatGPT and the GPT models"),
    ("Oracle", "Enterprise software", 1977, "Larry Ellison, Bob Miner, and Ed Oates", "Austin, Texas, USA",
     "Sells database software and cloud infrastructure.", "Oracle Database"),
    ("Samsung Electronics", "Electronics", 1969, "Lee Byung-chul (Samsung Group, 1938)",
     "Suwon, South Korea", "Makes smartphones, semiconductors, and displays.",
     "Galaxy phones, memory chips, and TVs"),
    ("Sony", "Electronics & entertainment", 1946, "Masaru Ibuka and Akio Morita", "Tokyo, Japan",
     "Makes consumer electronics, games, and entertainment.", "PlayStation, Bravia TVs, and cameras"),
    ("TSMC", "Semiconductor manufacturing", 1987, "Morris Chang", "Hsinchu, Taiwan",
     "World's largest dedicated semiconductor foundry.", "contract chip manufacturing"),
    ("Dell Technologies", "Computer hardware", 1984, "Michael Dell", "Round Rock, Texas, USA",
     "Makes personal computers, servers, and storage.", "Dell PCs and servers"),
    ("HP (Hewlett-Packard)", "Computer hardware", 1939, "Bill Hewlett and Dave Packard",
     "Palo Alto, California, USA", "Makes personal computers and printers.", "PCs and printers"),
    ("Cisco Systems", "Networking hardware", 1984, "Leonard Bosack and Sandy Lerner",
     "San Jose, California, USA", "Makes networking equipment and software.", "routers and switches"),
    ("Twitter (X)", "Social media", 2006, "Jack Dorsey, Biz Stone, Evan Williams, and Noah Glass",
     "San Francisco, California, USA", "A real-time social messaging platform; renamed X after its 2022 acquisition.",
     "the X/Twitter platform"),
    ("Uber", "Ride-hailing & delivery", 2009, "Travis Kalanick and Garrett Camp",
     "San Francisco, California, USA", "Operates ride-hailing and food-delivery platforms.", "Uber and Uber Eats"),
    ("Airbnb", "Online lodging marketplace", 2008, "Brian Chesky, Joe Gebbia, and Nathan Blecharczyk",
     "San Francisco, California, USA", "Runs a marketplace for short-term lodging and experiences.",
     "the Airbnb platform"),
    ("PayPal", "Financial technology", 1998, "Peter Thiel, Max Levchin, Luke Nosek, and Ken Howery",
     "San Jose, California, USA", "Provides online payments and money transfer.", "PayPal and Venmo"),
    ("Spotify", "Music streaming", 2006, "Daniel Ek and Martin Lorentzon", "Stockholm, Sweden",
     "Operates an audio streaming service.", "the Spotify app"),
    ("Toyota", "Automotive", 1937, "Kiichiro Toyoda", "Toyota City, Japan",
     "World's largest automaker by volume.", "Corolla, Camry, and the Prius hybrid"),
    ("Volkswagen", "Automotive", 1937, "the German Labour Front", "Wolfsburg, Germany",
     "A global automaker and parent of several car brands.", "the Golf and the Beetle"),
    ("Ford Motor Company", "Automotive", 1903, "Henry Ford", "Dearborn, Michigan, USA",
     "An American automaker that pioneered assembly-line production.", "the Model T, Mustang, and F-150"),
    ("General Motors", "Automotive", 1908, "William C. Durant", "Detroit, Michigan, USA",
     "An American automaker.", "Chevrolet, GMC, Cadillac, and Buick"),
    ("Honda", "Automotive & motorcycles", 1948, "Soichiro Honda", "Tokyo, Japan",
     "Makes cars, motorcycles, and power equipment.", "the Civic, Accord, and CR-V"),
    ("BMW", "Automotive", 1916, "Founded in Munich", "Munich, Germany",
     "A German maker of luxury vehicles and motorcycles.", "the 3 Series and M cars"),
    ("Ferrari", "Automotive (luxury)", 1947, "Enzo Ferrari", "Maranello, Italy",
     "An Italian maker of high-performance sports cars.", "luxury sports cars and Formula 1 racing"),
    ("Walmart", "Retail", 1962, "Sam Walton", "Bentonville, Arkansas, USA",
     "World's largest retailer by revenue.", "Walmart stores and Sam's Club"),
    ("Costco", "Retail (warehouse club)", 1983, "James Sinegal and Jeffrey Brotman",
     "Issaquah, Washington, USA", "Operates membership warehouse clubs.", "Costco warehouses and Kirkland Signature"),
    ("The Home Depot", "Retail (home improvement)", 1978, "Bernie Marcus and Arthur Blank",
     "Atlanta, Georgia, USA", "The largest home-improvement retailer.", "home-improvement stores"),
    ("Nike", "Apparel & footwear", 1964, "Phil Knight and Bill Bowerman (as Blue Ribbon Sports)",
     "Beaverton, Oregon, USA", "Designs athletic footwear and apparel.", "Air Jordan and Nike shoes"),
    ("Adidas", "Apparel & footwear", 1949, "Adi Dassler", "Herzogenaurach, Germany",
     "A German maker of athletic footwear and apparel.", "athletic shoes and sportswear"),
    ("McDonald's", "Fast food", 1940, "Richard and Maurice McDonald (franchised by Ray Kroc from 1955)",
     "Chicago, Illinois, USA", "World's largest fast-food restaurant chain.", "the Big Mac and fries"),
    ("Starbucks", "Coffeehouses", 1971, "Jerry Baldwin, Zev Siegl, and Gordon Bowker",
     "Seattle, Washington, USA", "The largest coffeehouse chain.", "coffee and espresso drinks"),
    ("The Coca-Cola Company", "Beverages", 1886, "Asa Candler (drink invented by John Pemberton)",
     "Atlanta, Georgia, USA", "Makes and sells nonalcoholic beverages.", "Coca-Cola, Sprite, and Fanta"),
    ("PepsiCo", "Food & beverages", 1965, "merger of Pepsi-Cola and Frito-Lay", "Purchase, New York, USA",
     "Makes snacks and beverages.", "Pepsi, Lay's, Gatorade, and Doritos"),
    ("The Walt Disney Company", "Media & entertainment", 1923, "Walt Disney and Roy O. Disney",
     "Burbank, California, USA", "A media and entertainment conglomerate.",
     "Disney films, theme parks, Pixar, Marvel, and ESPN"),
    ("Boeing", "Aerospace & defense", 1916, "William Boeing", "Arlington, Virginia, USA",
     "Makes commercial jets, defense systems, and spacecraft.", "the 737 and 787 airliners"),
    ("JPMorgan Chase", "Banking & finance", 2000, "merger of J.P. Morgan and Chase Manhattan",
     "New York City, New York, USA", "The largest U.S. bank by assets.", "consumer and investment banking"),
    ("Goldman Sachs", "Investment banking", 1869, "Marcus Goldman", "New York City, New York, USA",
     "A global investment bank.", "investment banking and trading"),
    ("Visa", "Financial services (payments)", 1958, "Bank of America (as BankAmericard)",
     "Foster City, California, USA", "Operates a global card payments network.", "Visa payment cards"),
    ("Mastercard", "Financial services (payments)", 1966, "a group of U.S. banks",
     "Purchase, New York, USA", "Operates a global card payments network.", "Mastercard payment cards"),
    ("Berkshire Hathaway", "Conglomerate (holding)", 1839,
     "originally a textile maker; led by Warren Buffett from 1965", "Omaha, Nebraska, USA",
     "A holding company owning many businesses and large equity stakes.", "GEICO, BNSF Railway, and See's Candies"),
    ("ExxonMobil", "Oil & gas", 1999, "merger of Exxon and Mobil (roots in Standard Oil, 1870)",
     "Spring, Texas, USA", "An integrated oil and gas company.", "fuels and petrochemicals"),
    ("Saudi Aramco", "Oil & gas", 1933, "founded as the California-Arabian Standard Oil Company",
     "Dhahran, Saudi Arabia", "The world's largest oil producer by output.", "crude oil and natural gas"),
    ("Pfizer", "Pharmaceuticals", 1849, "Charles Pfizer and Charles Erhart",
     "New York City, New York, USA", "Develops and makes medicines and vaccines.", "vaccines and prescription drugs"),
    ("Johnson & Johnson", "Pharmaceuticals & consumer health", 1886,
     "Robert Wood Johnson I and his brothers", "New Brunswick, New Jersey, USA",
     "Makes pharmaceuticals and medical devices.", "medical devices and consumer health products"),
    ("Intel", "Semiconductors", 1968, "Gordon Moore and Robert Noyce", "Santa Clara, California, USA",
     "Designs and manufactures microprocessors.", "Core and Xeon processors"),
    ("Qualcomm", "Semiconductors & telecom", 1985, "Irwin Jacobs and Andrew Viterbi",
     "San Diego, California, USA", "Designs mobile chips and wireless technology.", "Snapdragon processors"),
    ("AMD", "Semiconductors", 1969, "Jerry Sanders and others", "Santa Clara, California, USA",
     "Designs CPUs and GPUs.", "Ryzen and Radeon processors"),
    ("Reddit", "Social media", 2005, "Steve Huffman and Alexis Ohanian", "San Francisco, California, USA",
     "A social news aggregation and discussion site.", "the Reddit forums"),
    ("LinkedIn", "Social media (professional)", 2003, "Reid Hoffman and others",
     "Sunnyvale, California, USA", "A professional networking platform owned by Microsoft.",
     "the LinkedIn network"),
    ("Aston Martin", "Automotive", 1913, "Lionel Martin and Robert Bamford", "Gaydon, Warwickshire, UK",
     "A British manufacturer of luxury sports cars and grand tourers.",
     "Vantage, DB11, DBS, and James Bond's DB5"),
    ("Lamborghini", "Automotive (luxury)", 1963, "Ferruccio Lamborghini", "Sant'Agata Bolognese, Italy",
     "An Italian manufacturer of luxury sports cars and SUVs, operating as a subsidiary of the Audi/Volkswagen Group.",
     "Aventador, Huracan, Urus, and Revuelto"),
    ("McLaren", "Automotive (luxury)", 1985, "Bruce McLaren (McLaren Racing, 1963)", "Woking, Surrey, UK",
     "A British manufacturer of high-performance sports cars.",
     "F1, P1, 720S, and Artura"),
    ("Jaguar", "Automotive", 1922, "William Lyons and William Walmsley (as Swallow Sidecar)", "Coventry, West Midlands, UK",
     "A British luxury vehicle brand, owned by Jaguar Land Rover (subsidiary of Tata Motors).",
     "E-Type, F-Type, and XF"),
    ("Land Rover", "Automotive", 1948, "Maurice Wilks", "Coventry, West Midlands, UK",
     "A British all-wheel-drive vehicle brand, owned by Jaguar Land Rover (subsidiary of Tata Motors).",
     "Defender, Discovery, and Range Rover"),
    ("Audi", "Automotive (luxury)", 1909, "August Horch", "Ingolstadt, Bavaria, Germany",
     "A German luxury automaker and part of the Volkswagen Group.",
     "the A4, A6, Q5, and quattro all-wheel drive"),
    ("Chevrolet", "Automotive", 1911, "Louis Chevrolet and William C. Durant", "Detroit, Michigan, USA",
     "An American automaker and a division of General Motors.",
     "the Corvette, Camaro, and Silverado"),
    ("GMC", "Automotive (trucks & SUVs)", 1911, "the General Motors Truck Company", "Detroit, Michigan, USA",
     "An American brand of trucks and SUVs, a division of General Motors.",
     "the Sierra and Yukon"),
    ("Jeep", "Automotive (SUVs & off-road)", 1943, "Willys-Overland", "Toledo, Ohio, USA",
     "An American off-road and SUV brand, part of Stellantis.",
     "the Wrangler and Grand Cherokee"),
    ("Kia", "Automotive", 1944, "Kim Cheol-ho", "Seoul, South Korea",
     "A South Korean automaker affiliated with the Hyundai Motor Group.",
     "the Sportage, Telluride, and EV6"),
    ("Lexus", "Automotive (luxury)", 1989, "Toyota", "Nagoya, Aichi, Japan",
     "The luxury vehicle division of Toyota.",
     "the RX, ES, and LS"),
]


TEMPLATE = """# {name}

## Overview
{name} is a {industry} company headquartered in {hq}. {description}

## Facts
- Name: {name}
- Industry: {industry}
- Founded: {founded}
- Founders: {founders}
- Headquarters: {hq}
- Known for: {known_for}

## Notes
{name} was founded in {founded} by {founders}, and is headquartered in {hq}. {description} It is best
known for {known_for}.
"""


def main():
    out = os.path.join("rion_memory", "03-Knowledge", "companies")
    os.makedirs(out, exist_ok=True)
    seen = set()
    nchar = 0
    written = 0
    for name, industry, founded, founders, hq, desc, known in COMPANIES:
        if name in seen:
            continue                                     # de-dupe accidental repeats
        seen.add(name)
        body = TEMPLATE.format(name=name, industry=industry, founded=founded, founders=founders,
                               hq=hq, description=desc, known_for=known)
        nchar += len(body)
        fname = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-") + ".md"
        with open(os.path.join(out, fname), "w", encoding="utf-8") as f:
            f.write(body)
        written += 1
    print(f"wrote {written} company notes ({nchar:,} chars, ~{nchar // 4:,} tokens est.) -> {out}/")


if __name__ == "__main__":
    main()
