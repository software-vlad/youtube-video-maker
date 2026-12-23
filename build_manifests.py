#!/usr/bin/env python3
"""
================================================================================
GRATEFUL DEAD: ACID TESTS, SECRET LORE & CRAZY UNTOLD TALES (1959 - 2026)
Pro YouTube Deep-Dive Visual & Video Search Manifest Generator
Generates:
  - image_queries.json   (300 curated IRL, secret lore, Acid Test, prank & chaos queries)
  - youtube_queries.json (110 high-signal weird tales, dosing pranks, feuds & rare clips)
================================================================================
"""

import json
from colorama import init, Fore, Style

init(autoreset=True)


def generate_image_manifest() -> list[str]:
    """Generates 300 distinct, high-signal visual search queries for a gripping
    Grateful Dead deep-dive documentary focused on the wildest hidden stories:
    CIA MKUltra experiments, Jerry's missing finger, Owsley's all-meat diet &
    acid empire, Playboy coffee dosing, the 1968 staircase shove & secret firings,
    Lenny Hart's embezzlement, Veneta Naked Pole Guy, Wall of Sound madness,
    the Cornell '77 CIA hoax, Giza pyramids eclipse, Betty Boards in a storage
    locker, Pizza Tapes theft, and the 2024-2026 Sphere, GD60 & final farewells.
    """
    raw_queries: list[str] = []

    # -------------------------------------------------------------------------
    # 1. MKULTRA LAB RATS, LOST FINGERS & THE ACID TESTS (1959 - 1966)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Menlo Park VA Hospital 1959 building exterior CIA MKUltra LSD study",
            "Ken Kesey young Stanford student 1960s black and white archive photo",
            "Robert Hunter young beatnik 1960s Menlo Park CIA LSD subject portrait",
            "Jerry Garcia right hand missing middle finger close up guitar pick",
            "Jerry Garcia childhood 1940s San Francisco family photo Tiff Garcia",
            "Dana Morgan Music Store Palo Alto 1960s storefront Jerry Garcia",
            "Mother McCree's Uptown Jug Champions 1964 Palo Alto archive photo",
            "Bob Weir teenage 1964 New Year's Eve Palo Alto meeting Jerry Garcia",
            "Magoo's Pizza Parlor Menlo Park 1965 The Warlocks first concert",
            "Funk and Wagnalls dictionary Grateful Dead page definition close up",
            "Phil Lesh 1965 avant garde classical trumpet student Mills College",
            "Ken Kesey La Honda California redwoods cabin 1965 Merry Pranksters",
            "Further bus Ken Kesey Neal Cassady painted psychedelic 1964",
            "Neal Cassady throwing sledgehammer spinning Merry Pranksters 1965",
            "Hells Angels Sonny Barger arriving Ken Kesey La Honda party 1965",
            "Muir Beach Acid Test December 1965 Grateful Dead psychedelic flyers",
            "Fillmore Acid Test January 1966 strobe lights liquid light show",
            "Wavy Gravy Hugh Romney 1966 Acid Test electric Kool Aid garbage can",
            "Watts Acid Test Los Angeles February 1966 fire breathing crazy crowd",
            "Pink house Watts Los Angeles 1966 Grateful Dead next to brothel",
            "Barbara marijuana fruitcake brownies Watts 1966 policeman prank",
            "Owsley Bear Stanley 1966 refrigerator filled only with slabs of raw steak",
            "Jerry Garcia and Bill Kreutzmann sneaking hamburgers away from Owsley 1966",
            "Trips Festival Longshoremen's Hall San Francisco January 1966",
            "Big Brother and the Holding Company Grateful Dead Avalon Ballroom 1966",
            "Ron Pigpen McKernan young 1965 Hammond organ harmonica Thunderbird wine",
            "Pigpen drinking bottle of Thunderbird wine backstage 1966 candid",
            "Janis Joplin and Pigpen drinking Southern Comfort backstage 1966",
            "Early Grateful Dead Warlocks promotional poster 1965 rare",
            "San Jose Acid Test 1965 Grateful Dead microphone feedback chaos",
            "Mountain Girl Carolyn Adams Merry Pranksters bus 1965 candid",
            "Ken Babbs Merry Pranksters microphone Acid Test tapes 1966",
            "Golden Gate Park Panhandle free flatbed truck concert Grateful Dead 1966",
            "Jerry Garcia playing Sunburst Gibson Les Paul early 1966 Acid Test",
            "Phil Lesh holding first Guild Starfire bass 1966 backstage",
            "Grateful Dead sleeping on floor cramped rehearsal room 1966",
            "Herb Greene Grateful Dead early Victorian portrait 1966 San Francisco",
            "Chet Helms Family Dog Avalon Ballroom posters 1966",
            "Bill Graham Fillmore Auditorium 1966 arguing with hippies door",
            "San Francisco Oracle underground psychedelic newspaper 1966 cover",
        ]
    )

    # -------------------------------------------------------------------------
    # 2. BEAR'S ACID EMPIRE, THE STAIRCASE SHOVE & ASHBURY RAID (1967 - 1968)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Augustus Owsley Stanley III Bear 1967 mugshot arraignment sunglasses",
            "Owsley Bear Stanley Orinda California LSD lab police raid December 1967",
            "350000 doses White Lightning Blue Cheer Monterey Purple LSD tablets",
            "710 Ashbury Street San Francisco Victorian house exterior 1967",
            "Grateful Dead October 2 1967 710 Ashbury Street police narcotics bust",
            "Bob Weir Pigpen Danny Rifkin Rock Scully arrested mugshots 1967",
            "Grateful Dead October 1967 press conference after drug bust laughing",
            "Human Be-In Golden Gate Park January 14 1967 Timothy Leary hippies",
            "Monterey Pop Festival June 1967 Grateful Dead stage behind Jimi Hendrix",
            "Jerry Garcia and Jimi Hendrix backstage Monterey Pop 1967",
            "Olompali Ranch Novato California 1966 1969 mansion swimming pool hippies",
            "Grateful Dead Aoxomoxoa album cover Rick Griffin hidden words",
            "Carousel Ballroom San Francisco 1968 backstage stairwell argument",
            "Jerry Garcia angry confronting Phil Lesh 1968 Carousel Ballroom",
            "Anthem of the Sun 1968 studio splicing tape reels chaos",
            "Bob Weir and Pigpen secret August 1968 band firing meeting tape",
            "Mickey and the Hartbeats October 1968 The Matrix San Francisco jazz club",
            "Rock Scully Grateful Dead manager 1968 stressed backstage portrait",
            "Tom Constanten TC joining Grateful Dead keyboards 1968 Scientology",
            "Mickey Hart young 1967 joining Grateful Dead second drummer",
            "Columbia University student protests 1968 Grateful Dead flatbed truck",
            "Terminal Island Lompoc federal prison 1970 Owsley Stanley workshop",
            "Owsley Bear Stanley handcrafted bronze Steal Your Face belt buckle",
            "Bear's Choice Dancing Bears album back cover 1973 Bob Thomas art",
            "Steal Your Face lightning bolt skull stencil road case 1970s",
            "Pacific High Recording studio San Francisco 1969 Aoxomoxoa debt",
            "Warner Bros Records 1969 180000 dollar debt letter Grateful Dead",
            "Grateful Dead 1968 Shrine Auditorium Los Angeles backstage",
            "Bob Weir practicing McCoy Tyner jazz chords on guitar 1968",
            "Pigpen sitting alone backstage harmonica 1968 candid",
            "Neal Cassady railroad tracks San Miguel de Allende Mexico February 1968",
            "Jerry Garcia somber after Neal Cassady death 1968",
            "Grateful Dead playing Lake Tahoe Kings Beach Bowl 1968 snow",
            "Fillmore West 1969 Live Dead multi track recording tape machine",
            "Alembic sound workshop Dan Healy Ron Wickersham 1969 wires",
            "Grateful Dead crew Hells Angels Chocolate George funeral 1967",
            "Alton Kelley Stanley Mouse skull and roses skeleton poster 1966",
            "710 Ashbury Street tourists staring at porch 1967 Haight Street",
            "Jerry Garcia red Gibson SG 1968 onstage Fillmore West",
            "Owsley Stanley metal casting workshop 1970s sculptural belt buckles",
        ]
    )

    # -------------------------------------------------------------------------
    # 3. DOSING COFFEE, 800-HIT FROSTING, WOODSTOCK & ALTAMONT (1969 - 1970)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Playboy After Dark January 18 1969 Hugh Hefner Jerry Garcia poncho",
            "Playboy After Dark CBS Television City stage coffee urn LSD prank",
            "Shel Silverstein and Jerry Garcia Sausalito No Name bar 1968",
            "Hugh Hefner smoking pipe confused during Grateful Dead Lovelight 1969",
            "Fillmore Auditorium San Francisco November 7 1969 birthday cake frosting",
            "Jerry Garcia eating LSD cake frosting backstage 1969",
            "Woodstock Festival August 16 1969 Grateful Dead torrential rain mud",
            "Grateful Dead Woodstock stage electrical sparks shocking Jerry Garcia",
            "Bob Weir knocked back by electric shock Woodstock 1969 mic",
            "Wavy Gravy Hog Farm Woodstock breakfast in bed for 400000",
            "Altamont Speedway Free Festival December 6 1969 Hells Angels pool cues",
            "Marty Balin Jefferson Airplane punched unconscious Altamont 1969",
            "Grateful Dead helicopter escaping Altamont Speedway 1969",
            "Sam Cutler Rolling Stones and Grateful Dead tour manager 1969",
            "New Orleans French Quarter 710 Iberville hotel January 31 1970 police bust",
            "Grateful Dead mugshots New Orleans jail January 1970 Truckin",
            "Busted down on Bourbon Street New Orleans Times Picayune headline 1970",
            "Festival Express train June 1970 Canada Grateful Dead Janis Joplin",
            "Janis Joplin Jerry Garcia Rick Danko drunk jamming on train 1970",
            "Calgary liquor store Festival Express train crew buying out entire stock 1970",
            "Zachariah 1971 psychedelic western film Jerry Garcia falling off horse",
            "Zabriskie Point 1970 Michelangelo Antonioni Jerry Garcia desert studio",
            "Miles Davis and Grateful Dead Fillmore West April 1970 backstage",
            "Crosby Stills Nash and Young Jerry Garcia pedal steel Teach Your Children",
            "Workingman's Dead 1970 San Francisco alley sepia group photo",
            "American Beauty 1970 Wally Heider Studios acoustic guitars",
            "David Nelson New Riders of the Purple Sage Jerry Garcia pedal steel 1970",
            "The Doors Jim Morrison and Grateful Dead backstage 1967 1969",
            "Grace Slick dosing Richard Nixon White House tea prank 1970",
            "Capitol Theatre Port Chester February 1971 Grateful Dead ESP experiment",
            "Maimonides Medical Center dream telepathy study Grateful Dead 1971",
            "Stanley Krippner telepathy slides Grateful Dead concertgoers 1971",
            "Bob Weir riding horse Marin County ranch 1970",
            "Jerry Garcia banjo Old and in the Way rehearsals 1973",
            "Owsley Stanley federal bail revoked 1970 Marin County courtroom",
            "Grateful Dead 1970 Harpur College Binghamton acoustic set",
            "KQED studios San Francisco August 1970 Grateful Dead barefoot television taping",
            "Mickey Hart Ranch Novato California Rolling Stone 1970 group crew photo",
            "Duane Allman jamming onstage with Grateful Dead Fillmore East April 1971",
            "Beach Boys onstage with Grateful Dead Fillmore East April 27 1971",
        ]
    )

    # -------------------------------------------------------------------------
    # 4. THE REVEREND THIEF, BETTY BOARDS & NAKED POLE GUY (1971 - 1973)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Lenny Hart Grateful Dead finance manager 1969 San Rafael portrait",
            "Leonard B Hart Rev Lenny Hart San Diego arrest fake baptism July 1971",
            "Sunshine Co fake bank account Marin County embezzlement check 1970",
            "Mickey Hart leaving Grateful Dead February 1971 sad backstage",
            "Mickey Hart Novato ranch percussion barn studying world drums 1972",
            "Mickey Hart playing snare drum on father Lenny Hart coffin February 1975",
            "He's Gone lyric sheet Robert Hunter Steal Your Face 1972",
            "Grateful Dead Skull and Roses 1971 rejected Skull Fuck album title story",
            "Dead Freaks Unite 1971 Grateful Dead LP fan club flyer insert",
            "Pigpen Ron McKernan frail sick 1972 final European tour backstage",
            "Grateful Dead Europe 72 Bozo and Bolo double decker tour buses",
            "Bozo clown mask Grateful Dead crew members Europe 1972",
            "Jerry Garcia Alligator Fender Stratocaster Nash Rambler bumper sticker 1972",
            "Hollywood Bowl 1972 Pigpen final Grateful Dead concert June 17",
            "Ron Pigpen McKernan March 8 1973 Corte Madera obituary Alta Mesa grave",
            "Keystone Korner San Francisco 1971 Donna Jean Godchaux approaching Jerry",
            "Keith Godchaux grand piano 1972 Grateful Dead stage",
            "Veneta Oregon Country Fair August 27 1972 100 degree heat crowd",
            "Springfield Creamery Ken Kesey yogurt containers Veneta 1972",
            "Naked Pole Guy Veneta Oregon 1972 dancing on wooden pole behind Jerry",
            "Sunshine Daydream 1972 16mm film camera crew logging stage",
            "Betty Cantor-Jackson soundboard mixing Nagra reel to reel 1970s",
            "Betty Boards Grateful Dead master reels stored in Marin storage locker 1986",
            "Robert Hunter at typewriter Marin County writing Terrapin Station lyrics",
            "Grateful Dead Records 1973 San Rafael warehouse boxes Wake of the Flood",
            "Ron Rakow Grateful Dead Records business executive 1973",
            "Watkins Glen Summer Jam July 28 1973 600000 crowd aerial view",
            "Allman Brothers The Band Grateful Dead Watkins Glen backstage 1973",
            "Jerry Garcia Doug Irwin Wolf guitar peacock inlay close up 1973",
            "Bill Kreutzmann solo drummer 1971 1974 exhausted behind kit",
            "Phil Lesh Alembic quadraphonic bass Godfather custom switches 1974",
            "Ned Lagin Seastones modular synthesizer backstage 1974",
            "Grateful Dead France Chateau d'Herouville June 1971 pool party",
            "Beat Club Bremen Germany April 21 1972 Grateful Dead psychedelic TV green screen",
            "Bob Weir wearing pink polo or cowboy hat 1972 Ace album sessions",
            "Tivoli Gardens Copenhagen April 1972 Grateful Dead stage",
            "Bickershaw Festival Wigan England May 1972 mud rain",
            "Grateful Dead crew tossing pie or shaving cream prank 1972",
            "Hells Angels guarding Grateful Dead backstage Manhattan 1971",
            "Jerry Garcia and Merl Saunders Keystone Berkeley 1973 jam",
        ]
    )

    # -------------------------------------------------------------------------
    # 5. WALL OF SOUND, CORNELL CIA HOAX & PYRAMID ECLIPSE (1974 - 1979)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Grateful Dead Wall of Sound 1974 Cow Palace massive 40 foot speaker tower",
            "Wall of Sound 26400 watts McIntosh MC2300 amplifier racks 1974",
            "Grateful Dead dual phase canceling microphones taped together 1974",
            "Wall of Sound semi trucks scaffolding crew rigging 75 tons 1974",
            "Owsley Stanley Rick Turner Ron Wickersham inspecting Wall of Sound 1974",
            "Winterland Ballroom San Francisco October 1974 farewell shows marquee",
            "Jerry Garcia locked in editing room Grateful Dead Movie 1975 1977",
            "The Grateful Dead Movie 1977 Gary Gutierrez psychedelic animation skeleton",
            "Grateful Dead Movie premiere 1977 theater box office financial loss",
            "Blues for Allah 1975 Bob Weir living room studio Ace's Mill Valley",
            "Terrapin Station 1977 London Keith Olsen orchestral choir argument",
            "Barton Hall Cornell University May 8 1977 indoor track venue",
            "Cornell May 8 1977 May snowstorm students leaving concert",
            "Cornell 77 Grateful Dead ticket stub May 8 1977 peanut butter sandwich myth",
            "Grateful Dead Cornell 77 CIA MKUltra hoax internet forum meme",
            "Bob Weir Take a Step Back crowd banter Barton Hall 1977",
            "Englishtown Raceway New Jersey September 3 1977 100000 crowd",
            "Great Pyramid of Giza Egypt September 1978 Grateful Dead stage",
            "Sphinx Giza Desert 1978 Grateful Dead equipment truck stuck in sand",
            "Camels towing Grateful Dead gear in Giza desert 1978",
            "King's Chamber inside Great Pyramid echo microphone wires 1978",
            "Hamza El Din Sudanese oud player with Grateful Dead Giza 1978",
            "Total lunar eclipse September 16 1978 above Great Pyramid Grateful Dead",
            "Jerry Garcia arms crossed windblown in front of Pyramids 1978 Adrian Boot",
            "Bob Weir Bill Kreutzmann in broken cast arm Egypt 1978",
            "Anwar Sadat wife Jihan Sadat charity Faith and Hope Society Egypt 1978",
            "Ken Kesey and Mountain Girl riding camels in Egypt 1978",
            "Keith Godchaux falling asleep at piano 1978 backstage tension",
            "Keith and Donna Godchaux leaving Grateful Dead February 1979",
            "Brent Mydland young bearded Hammond B3 joining Grateful Dead 1979",
            "Shakedown Street 1978 Lowell George producer weird disco sessions",
            "Winterland Closing December 31 1978 giant glowing joint Bill Graham",
            "Grateful Dead eating breakfast at sunrise January 1 1979 Winterland",
            "Blues Brothers Dan Aykroyd John Belushi opening Winterland 1978 Grateful Dead",
            "Dan Healy soundboard Front of House 1970s switches knobs",
            "Travis Bean aluminum neck white guitar Jerry Garcia 1976 1977",
            "Mickey Hart Apocalypse Now Rhythm Devils The Beam studio 1979",
            "Grateful Dead Club Front San Rafael secret rehearsal warehouse",
            "Jerry Garcia playing pedal steel guitar with Hells Angels party",
            "Ornette Coleman and Jerry Garcia 1988 Virgin Beauty studio session",
        ]
    )

    # -------------------------------------------------------------------------
    # 6. THE BRIEFCASE, THE COMA & KEYBOARDIST CURSE (1980 - 1995)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Jerry Garcia black leather briefcase 1980s backstage secrecy",
            "Keith Godchaux July 1980 Marin County car crash fatal memorial",
            "Radio City Music Hall October 1980 acoustic shows Franken and Davis comedy",
            "Al Franken and Tom Davis hosting Grateful Dead Halloween 1980 Radio City",
            "Warfield Theatre San Francisco 1980 acoustic Dead",
            "Jerry Garcia Golden Gate Park January 1985 drug arrest BMW",
            "Jerry Garcia July 1986 diabetic coma Marin General Hospital news",
            "Merle Saunders teaching Jerry Garcia guitar chords again 1986",
            "Marin County Veterans Auditorium 1987 recording In the Dark lights off",
            "Jerry Garcia Touch of Grey 1987 skeleton marionette music video",
            "Deadheads Touchheads 1987 Shakedown Street parking lot chaos",
            "Bob Weir wearing neon pink polo short shorts 1980s stage",
            "Brent Mydland and Jerry Garcia smiling eyes onstage 1989",
            "Brent Mydland July 26 1990 Oakley California fatal overdose news",
            "Vince Welnick Tubes keyboardist joining Grateful Dead 1990",
            "Bruce Hornsby accordion and grand piano sitting in Grateful Dead 1991",
            "John Perry Barlow Wyoming rancher Electronic Frontier Foundation 1990",
            "John Perry Barlow and Dick Cheney unlikely political photo",
            "Ben and Jerry's Cherry Garcia ice cream pint 1987 trademark story",
            "Jerry Garcia scuba diving gear Kailua Kona Hawaii 1990s",
            "Jerry Garcia Doug Irwin Tiger and Rosebud guitars close up",
            "Jerry Garcia MIDI synthesizer trumpet guitar solo 1990s stage",
            "Deer Creek Music Center Indiana July 2 1995 gatecrashing fence riot",
            "Deer Creek 1995 police tear gas Grateful Dead death threat note",
            "Soldier Field Chicago July 9 1995 Jerry Garcia final concert",
            "Serenity Knolls Forest Knolls California August 9 1995",
            "Golden Gate Park August 13 1995 Jerry Garcia memorial candlelight vigil",
            "Jerry Garcia ashes scattered Ganges River India 1996",
            "Bob Weir throwing Jerry ashes off boat Golden Gate Bridge 1996",
            "Phil Lesh 1998 liver transplant surgery scar Cody miracle",
            "Vince Welnick 2006 tragic death Grateful Dead exclusion story",
            "Grateful Dead Rock and Roll Hall of Fame 1994 cardboard cutout Jerry",
            "Robert Hunter solo acoustic 1990s rare concert",
            "Grateful Dead taping section forest of microphone stands 1980s",
            "Alpine Valley Wisconsin 1989 mud rain parking lot Deadheads",
            "Madison Square Garden September 1990 Branford Marsalis saxophone",
            "Ornette Coleman jamming with Grateful Dead Oakland 1993",
            "Nitrous mafia balloons Grateful Dead Shakedown Street parking lot 1990s",
            "Bob Weir and Rob Wasserman acoustic bass duo 1989 backstage",
            "Jerry Garcia and David Grisman pizza tapes 1993 stolen master cassette story",
        ]
    )

    # -------------------------------------------------------------------------
    # 7. VAULT WARS, STEVE PARISH & BIZARRE CROSSOVERS (1995 - 2023)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Big Steve Parish roadie guarding Jerry Garcia guitar onstage",
            "Steve Parish and Ram Rod Grateful Dead crew backstage 1970s",
            "Grateful Dead Tape Vault Marin County temperature controlled shelves",
            "Dick Latvala Grateful Dead tape archivist headphones 1990s",
            "David Lemieux Grateful Dead vault reel to reel tape boxes",
            "Betty Cantor-Jackson winning back lost Betty Boards tapes 2017",
            "Grateful Dead tape vault venture capital collateral late 1990s fight",
            "Phil Lesh Terrapin Crossroads San Rafael California restaurant stage",
            "Phil Lesh refusing to join Dead and Company 2015",
            "Fare Thee Well July 2015 Soldier Field Chicago Trey Anastasio",
            "Owsley Stanley ashes placed on Fare Thee Well soundboard 2015",
            "Owsley Bear Stanley March 2011 Queensland Australia car crash site",
            "Bill Walton 7 foot NBA star playing tambourine backstage Grateful Dead",
            "Bill Walton tie dye shirt beaming behind Mickey Hart drum kit",
            "Ann Coulter and Tucker Carlson Deadhead concert photos unlikely fans",
            "Al Gore and Tipper Gore Deadheads White House Grateful Dead 1993",
            "Jim Irsay Colts owner buying Jerry Garcia Tiger guitar 957500 auction",
            "Wolf guitar auction 1.9 million dollars 2017 Brooklyn Bowl",
            "Alligator guitar Andy Logan 2023 collection",
            "John Mayer joining Dead and Company 2015 rehearsal Bob Weir",
            "Bob Weir lecturing Harvard Business School Grateful Dead marketing",
            "Grateful Dead Night San Francisco Giants stadium tie dye",
            "Jerry Garcia ties neckwear 1990s department store rack",
            "Long Strange Trip 2017 Martin Scorsese Amir Bar-Lev documentary premiere",
            "The Other One 2014 Bob Weir Netflix documentary still",
            "Steve Kimock Phil Lesh and Friends 1999 Warfield Trey Anastasio",
            "Robert Hunter September 23 2019 death tribute portrait",
            "John Perry Barlow February 7 2018 death EFF tribute",
            "Mickey Hart painting vibrational art drums Planet Drum",
            "Bill Kreutzmann Kauai Hawaii beach house drums",
            "Tom Constanten Dose Hermanos 2020s keyboard portrait",
            "Dennis McNally Grateful Dead publicist book signing",
            "Blair Jackson and David Gans radio studio Grateful Dead Hour",
            "Starfinder Stanley Owsley son archive foundation",
            "Dead and Company Oracle Park July 2023 final tour drones sky",
            "Grateful Dead UC Santa Cruz McHenry Library official archive",
        ]
    )

    # -------------------------------------------------------------------------
    # 8. SPHERE COSMOS, GD60 & THE FINAL FAREWELLS (2024 - 2026)
    # -------------------------------------------------------------------------
    raw_queries.extend(
        [
            "Dead and Company Las Vegas Sphere 2024 710 Ashbury liftoff visuals",
            "Dead and Company Sphere 2024 2025 Uncle Sam skeleton animation screen",
            "Bill Walton May 27 2024 death tribute Grateful Dead basketball jersey",
            "Grateful Dead Kennedy Center Honors December 2024 Washington DC",
            "Phil Lesh July 21 2024 final concert San Rafael California",
            "Phil Lesh October 25 2024 death tribute 84 years old portrait",
            "Bob Weir Mickey Hart Bill Kreutzmann CBS interview mourning Phil Lesh 2024",
            "MusiCares Person of the Year 2025 honoring Grateful Dead Los Angeles",
            "Dead and Company Las Vegas Sphere 2025 residency Bob Weir white beard",
            "Grateful Dead 60th Anniversary August 2025 Golden Gate Park San Francisco",
            "Bob Weir final concerts Golden Gate Park August 2025 Billy Strings Trey",
            "Enjoying the Ride 60 CD 60 hour Grateful Dead 2025 box set",
            "Betty Boards Foundation auction September 2025 Betty Cantor-Jackson",
            "Donna Jean Godchaux November 2 2025 death tribute Nashville 78",
            "Donna Jean Godchaux Muscle Shoals Elvis Presley 1969 session photo",
            "Bob Weir January 10 2026 death announcement 78 years old tribute",
            "Empire State Building lit up in tie dye colors January 2026 Bob Weir",
            "Homecoming Celebrating the Life of Bobby Weir Civic Center Plaza Jan 17 2026",
            "John Mayer singing Ripple Bob Weir memorial San Francisco January 2026",
            "Heart of Gold Band August 2026 Mystic Theatre Donna Jean tribute Steve Kimock",
            "Grahame Lesh Terrapin Roadshow 2026 concert stage",
            "Mickey Hart and Bill Kreutzmann final surviving core Grateful Dead 2026",
            "Jerry Garcia Bob Weir Phil Lesh Pigpen vintage 1967 smiling monochrome",
            "Steal Your Face cosmic galaxy space art tribute 2026",
        ]
    )

    seen = set()
    deduped_queries = []
    for q in raw_queries:
        cleaned = " ".join(q.split())
        if cleaned not in seen:
            seen.add(cleaned)
            deduped_queries.append(cleaned)

    return deduped_queries


def generate_youtube_manifest() -> list[str]:
    """Generates 110 distinct, high-signal YouTube video search queries packed
    with the Grateful Dead's wildest untold stories: CIA MKUltra origins,
    dosing pranks, the 1968 firing & staircase shove, Owsley's weird eccentricities,
    embezzlement, paranormal/myth conspiracies, crazy live chaos, and 2024-2026 tributes.
    """
    video_queries = [
        # ---------------------------------------------------------------------
        # 1. CIA MKULTRA ORIGINS, JERRY'S FINGER & ACID TEST CHAOS
        # ---------------------------------------------------------------------
        "Ken Kesey and Robert Hunter CIA MKUltra Menlo Park LSD experiment story",
        "How Jerry Garcia lost his middle finger childhood axe accident interview",
        "How the Grateful Dead got their name from a dictionary Phil Lesh story",
        "Grateful Dead Acid Tests rare 1966 documentary footage Ken Kesey Merry Pranksters",
        "Wavy Gravy telling the Acid Test electric Kool Aid Who Cares girl story",
        "Owsley Bear Stanley 1966 Watts Pink House brothel next door story",
        "Owsley Bear Stanley all meat zero carb diet Grateful Dead steak refrigerator story",
        "How Bob Weir met Jerry Garcia on New Year's Eve following a banjo story",
        "Grateful Dead 710 Ashbury Street October 1967 drug bust press conference footage",
        "The Warlocks 1965 Magoo's Pizza Parlor and early Acid Test audio history",
        "Neal Cassady Merry Pranksters Further bus wild driving footage 1964",
        "Trips Festival 1966 Longshoremen's Hall Jerry Garcia interview archive",
        "Grateful Dead 1967 Haight Ashbury free flatbed truck concert rare footage",
        "Stanley Krippner Grateful Dead 1971 ESP telepathy concert experiment documentary",
        "Grateful Dead Zachariah 1971 western why Jerry Garcia fell off a horse story",
        "Olompali Ranch 1966 1969 Grateful Dead secret hippie commune fire story",
        "Columbia University 1968 protests Grateful Dead flatbed truck secret show",
        "Barbara marijuana brownies police officer 1966 Watts Pink House Owsley story",
        # ---------------------------------------------------------------------
        # 2. DOSING PRANKS, PLAYBOY COFFEE, 800-HIT CAKE & WILDEST ANTICS
        # ---------------------------------------------------------------------
        "Bill Kreutzmann on Conan telling the Playboy After Dark LSD coffee story",
        "Grateful Dead Playboy After Dark 1969 full appearance Mountains of the Moon Lovelight",
        "Jerry Garcia telling the 800 hits of LSD birthday cake frosting story interview",
        "Grateful Dead November 7 1969 Fillmore Auditorium Acid Cake show audio",
        "Grateful Dead Woodstock 1969 electric shock stage story Bob Weir Jerry Garcia",
        "Altamont 1969 why the Grateful Dead fled by helicopter Sam Cutler interview",
        "Grateful Dead January 1970 New Orleans Bourbon Street drug bust story",
        "Festival Express 1970 Jerry Garcia Janis Joplin Rick Danko drunk on train footage",
        "Festival Express Calgary train crew buying out the liquor store scene",
        "Grateful Dead dosing the Rolling Stones or Jefferson Airplane stories",
        "Al Franken and Tom Davis hosting Grateful Dead Radio City 1980 comedy skits",
        "Jerry Garcia telling funny road stories David Letterman 1982 1987 interviews",
        "Bob Weir Late Night with David Letterman rare funny interviews",
        "Bill Kreutzmann wildest backstage pranks Deal book interview",
        "Big Steve Parish telling craziest Jerry Garcia and Grateful Dead road stories",
        "Grateful Dead Chateau d'Herouville France 1971 wet chaos pool party story",
        "Grateful Dead recording In the Dark 1987 inside a dark empty auditorium story",
        "Jerry Garcia and David Grisman The Pizza Tapes stolen master cassette story",
        # ---------------------------------------------------------------------
        # 3. SECRET FEUDS, STAIRCASE SHOVE, FIRINGS & EMBEZZLEMENT
        # ---------------------------------------------------------------------
        "Jerry Garcia threw Phil Lesh down the stairs 1968 You Play Motherfucker story",
        "Why the Grateful Dead tried to fire Bob Weir and Pigpen in 1968 documentary",
        "Mickey and the Hartbeats 1968 secret Matrix shows without Bob Weir and Pigpen",
        "Bob Weir talking about getting kicked out of Grateful Dead in 1968 interview",
        "Lenny Hart Mickey Hart's father embezzled 155000 from Grateful Dead story",
        "Mickey Hart drumming on his father Lenny Hart's coffin funeral story",
        "Why Mickey Hart left the Grateful Dead 1971 to 1974 documentary",
        "Why Tom Constanten left the Grateful Dead 1970 Scientology interview",
        "Keith and Donna Jean Godchaux why they left Grateful Dead 1979 tension story",
        "Why Deadheads hated Donna Jean Godchaux Playin in the Band scream story",
        "Phil Lesh autocratic fights and why he refused Dead and Company documentary",
        "Bruce Hornsby telling Jerry Garcia you don't know 20 years of burnout story",
        "Why Jerry Garcia hated being treated like a guru interview clip",
        "Grateful Dead manager Ron Rakow vs Rock Scully money disaster story",
        "Betty Cantor-Jackson story of losing and rescuing the Betty Boards tapes",
        "The Grateful Dead Vault venture capital fight after Jerry Garcia died",
        "Why Grateful Dead Records went broke in 1976 Wake of the Flood story",
        "Grateful Dead Skull and Roses 1971 why Warner Bros banned Skull Fuck title",
        # ---------------------------------------------------------------------
        # 4. BEAR'S SECRETS, WALL OF SOUND, CORNELL HOAX & EGYPT 1978
        # ---------------------------------------------------------------------
        "Owsley Bear Stanley documentary the Acid King and Wall of Sound genius",
        "The real story behind the Grateful Dead Dancing Bears and Steal Your Face logo",
        "Owsley Stanley rare audio interview on LSD Wall of Sound and prison",
        "Grateful Dead Wall of Sound 1974 engineering madness documentary",
        "Why the Wall of Sound nearly bankrupted the Grateful Dead 1974",
        "The Grateful Dead Movie 1977 animation behind the scenes Gary Gutierrez",
        "Cornell 5/8/77 Grateful Dead CIA MKUltra conspiracy theory explained",
        "Barton Hall May 8 1977 Take a Step Back and legendary Scarlet Fire audio",
        "Grateful Dead Egypt 1978 Great Pyramids lunar eclipse documentary",
        "Grateful Dead Egypt 1978 camels towing gear King's Chamber echo story",
        "Phil Lesh Searching for the Sound Egypt pyramids return of the gods mystery",
        "Hamza El Din and Grateful Dead Ollin Arageed Fire on the Mountain Egypt 1978",
        "Ned Lagin Seastones 1974 Grateful Dead sub-bass synth freakout story",
        "Grateful Dead 1978 Winterland closing New Year's Eve giant joint Bill Graham",
        "Veneta Oregon 1972 Sunshine Daydream Naked Pole Guy behind the scenes story",
        "Grateful Dead KQED 1970 barefoot TV taping rare full broadcast",
        "Grateful Dead Beat Club Germany April 1972 psychedelic TV special",
        "Terrapin Station 1977 why the band hated Keith Olsen's orchestral choir",
        # ---------------------------------------------------------------------
        # 5. CURSES, BRIEFCASES, COMA RECOVERY & WEIRD CELEBRITY LORE
        # ---------------------------------------------------------------------
        "The Grateful Dead keyboardist curse Pigpen Keith Brent Vince documentary",
        "Ron Pigpen McKernan tragic final days and why he never took LSD",
        "Jerry Garcia 1986 diabetic coma Merle Saunders teaching him guitar again",
        "Jerry Garcia's secret black briefcase Persian heroin addiction story",
        "Touch of Grey 1987 skeleton video behind the scenes and Touchheads backlash",
        "Deer Creek 1995 Grateful Dead gatecrashing riot and death threat letter story",
        "Brent Mydland tragic 1990 overdose and final concert emotional clips",
        "Vince Welnick tragic post-Grateful Dead isolation story documentary",
        "John Perry Barlow CIA Dick Cheney and Grateful Dead lyricist weird story",
        "Miles Davis opening for Grateful Dead Fillmore West 1970 story",
        "Ornette Coleman jamming with Grateful Dead 1993 Oakland story",
        "Branford Marsalis Eyes of the World 1990 Nassau Coliseum interview story",
        "Jerry Garcia scuba diving Hawaii and Cherry Garcia Ben & Jerry's story",
        "Bill Walton telling his favorite crazy Grateful Dead backstage stories",
        "Ann Coulter and Tucker Carlson weird love for the Grateful Dead interviews",
        "Jim Irsay buying Jerry Garcia Tiger guitar for nearly 1 million dollars",
        "How Jerry Garcia's ashes were scattered in the Ganges River India 1996",
        "Phil Lesh 1998 liver transplant Cody donor rap concert story",
        # ---------------------------------------------------------------------
        # 6. WILD LIVE ARCHIVES & 2024-2026 FINAL CHAPTER FAREWELLS
        # ---------------------------------------------------------------------
        "Grateful Dead Veneta Oregon 8/27/72 Bird Song Dark Star Sunshine Daydream",
        "Grateful Dead 4/17/72 Tivoli Copenhagen Denmark full video Pigpen",
        "Grateful Dead 10/19/74 Winterland Wall of Sound rare film footage",
        "Grateful Dead 12/31/78 Winterland Blues Brothers opening Sugar Magnolia",
        "Grateful Dead 10/31/80 Radio City Acoustic Ripple Frankenstein",
        "Grateful Dead 7/7/89 JFK Stadium Blow Away Brent Mydland fiery video",
        "Grateful Dead 7/9/95 Soldier Field Jerry Garcia final Black Peter So Many Roads",
        "Long Strange Trip documentary trailer Jerry Garcia untold moments",
        "Fare Thee Well 2015 Owsley Bear ashes on soundboard Starfinder Stanley story",
        "Dead and Company Las Vegas Sphere 2024 2025 full crazy visuals fan footage",
        "Bill Walton May 2024 tribute Grateful Dead and NBA memories",
        "Phil Lesh October 2024 passing tribute Bob Weir Mickey Hart Bill Kreutzmann",
        "Phil Lesh final concert July 2024 San Rafael Terrapin Station",
        "Grateful Dead Kennedy Center Honors December 2024 ceremony highlights",
        "MusiCares Person of the Year 2025 honoring Grateful Dead live performances",
        "Dead and Company Golden Gate Park August 2025 60th Anniversary Bob Weir final shows",
        "Donna Jean Godchaux November 2025 tribute Muscle Shoals to Grateful Dead",
        "Bob Weir January 2026 passing news report Empire State Building tie dye",
        "Homecoming Celebrating the life of Bobby Weir San Francisco Jan 17 2026",
        "The strangest Grateful Dead conspiracy theories and urban legends explained",
    ]

    seen = set()
    deduped = []
    for q in video_queries:
        cleaned = " ".join(q.split())
        if cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)

    return deduped


def main():
    print(Fore.CYAN + Style.BRIGHT + "=" * 76)
    print(
        Fore.YELLOW
        + Style.BRIGHT
        + "  GRATEFUL DEAD: SECRET LORE & CRAZY TALES (1959-2026) PRO MANIFEST BUILDER"
    )
    print(Fore.CYAN + Style.BRIGHT + "=" * 76)

    print(
        Fore.WHITE
        + "\n[1/3] Generating 300 curated, non-redundant Acid Test, prank & lore image queries..."
    )
    image_queries = generate_image_manifest()
    print(
        Fore.GREEN
        + f"      ✓ Synthesized {len(image_queries):,} unique high-signal image queries."
    )

    print(
        Fore.WHITE
        + "\n[2/3] Generating 110 high-impact dosing, feud, conspiracy & rare video queries..."
    )
    youtube_queries = generate_youtube_manifest()
    print(
        Fore.GREEN
        + f"      ✓ Synthesized {len(youtube_queries):,} high-action YouTube queries."
    )

    print(Fore.WHITE + "\n[3/3] Exporting clean decoupled JSON manifests...")

    with open("image_queries.json", "w", encoding="utf-8") as f:
        json.dump(image_queries, f, indent=2, ensure_ascii=False)
    print(Fore.GREEN + "      ✓ Written: image_queries.json")

    with open("youtube_queries.json", "w", encoding="utf-8") as f:
        json.dump(youtube_queries, f, indent=2, ensure_ascii=False)
    print(Fore.GREEN + "      ✓ Written: youtube_queries.json")

    print("\n" + Fore.CYAN + Style.BRIGHT + "=" * 76)
    print(
        Fore.GREEN
        + Style.BRIGHT
        + f"  TOTAL ASSET QUERIES READY: {len(image_queries) + len(youtube_queries):,}"
    )
    print(Fore.WHITE + f"  - Deep-Dive & Weird Lore Images : {len(image_queries):,}")
    print(Fore.WHITE + f"  - Crazy Tales/BTS/Rare Videos   : {len(youtube_queries):,}")
    print(Fore.CYAN + Style.BRIGHT + "=" * 76 + "\n")


if __name__ == "__main__":
    main()