# Vision missions and live image analysis

## Implementation and deployment status

Vision provides the operator-facing mission planner, route replay and comparison, search and exploration, offline fleet allocation, live frame matching, local floor-grid updates, and corridor previews for room-bound Quest and H40 sources. These features are accessible from the Maps view and the operator-only mission API.

| Area | Available | Field qualification |
| --- | --- | --- |
| A0 · execution timeline | Offline trace and stop audit | Synchronized robot execution and end-to-end timing |
| A1 · cameras and pose | Ground, distortion, mounting, range and pose analysis helpers | Independent metric checks and actual camera-to-robot transforms |
| A2 · corridors | Separate footprint-aware hypotheses, live visual grid and room-source previews | Physical clearance, transparent obstacles, current robot dimensions and source registration |
| A3 · navigation comparison | Offline route, motion and replay comparison | End-to-end results on each robot |
| A4 · Rider Pi | Advisory mission analysis | Supervised STOP, braking and physical A→B trials |
| A5 · Loona | Advisory mission analysis | Supervised platform-specific execution and protection |
| A6 · search | Multiple visual references, perspective hypotheses and ambiguity checks | Small transparent objects, occlusion and independent cross-camera identity evidence |
| A7 · coordination | Offline fleet allocation and reservation replay | Physical conflict handling and independent robot acceptance |

The next development step is to use current camera observations to corroborate the candidate corridors, and to evaluate recognition on real perspective changes and transparent or partially occluded targets. Motion qualification and calibrated map registration remain open.

## Obsługa panelu

W zakładce **Mapy** otwórz **Planowanie misji offline**. Wybierz robota, kierunek w A oraz narzędzie do ustawienia startu, celu, przeszkód lub pól o nieznanej przejezdności. Kliknij pole na siatce, a potem **Wyznacz trasę**. Okrąg przedstawia promień z zapasem. Strzałka pokazuje kierunek początkowy. Po zmianie danych trzeba przeliczyć podgląd.

**Przejazd A → B.** Możesz ustawić kierunek końcowy lub pozostawić dowolny. **Symuluj przejazd** porównuje manewry z przykładowymi limitami przyspieszenia, hamowania i skrętu. Wybierz **T Przeszkoda tymczasowa**, kliknij wolne pole i wpisz czas blokady w sekundach. Gdy blokada jest aktywna, dostępna jest symulacja uwzględniająca oczekiwanie i możliwy objazd. Kliknij ponownie pole z T, aby usunąć blokadę. [Zapis przejazdu](examples/mission-replay.json) pokazuje wynik audytu i pozwala przełączać wersje planu po zmianie przeszkód. Wersja pokazuje położenie w chwili przeliczenia. Potwierdzenie postoju wymaga dwóch kolejnych zgodnych pozycji i kierunków w B.

**Szukaj przedmiotu.** Wpisz opis albo wybierz aktywny egzemplarz z katalogu. Możesz również pobrać jeden dostępny kadr Xiaomi lub kamery wybranego robota z metadanymi RGB i zaznaczyć dwa przeciwległe rogi przedmiotu. Do planera trafia identyfikator złożony ze skrótu obrazu i współrzędnych prostokąta. Samo zaznaczenie pozostaje w przeglądarce. Możesz osobno włączyć analizę kolejnych obrazów.

Wybierz kierunek i narzędziem **V Widok** dodaj do 12 miejsc obserwacji. W edytorze każdy widok odpowiada jednemu umownemu obszarowi. Punkt B jest zbędny. **Wybierz następny widok** oblicza trasę z uwzględnieniem czasu dojazdu. **Symuluj brak celu** oznacza obejrzany obszar jako sprawdzony. **Symuluj zasłonięcie** pozostawia go na liście niesprawdzonych. Po obu działaniach program przenosi symulowany start do miejsca obserwacji i wybiera kolejny widok. Zegar symulacji uwzględnia przejazd i sekundę oględzin. Edycja planu zeruje historię. Potwierdzenie znalezienia wymaga danych obserwacyjnych. W wyniku z pliku prostokąt na schemacie kadru pokazuje położenie zgłoszone przez źródło.

Przycisk **Wczytaj misję (.json)** przyjmuje [przykład przejazdu](examples/mission-preview.json) albo [przykład szukania kubka](examples/mission-search.json). Plik otwiera się w trybie podglądu. Dla kubka program proponuje punkt obserwacji. Znalezienie wymaga osobnego potwierdzenia na świeżym obrazie. W sekcji **Płynność jazdy** wczytaj [ślad](examples/mission-trace.json) i porównaj czas postojów z momentami nadejścia decyzji. Przerwa w obserwacji oznacza brak wiedzy o ruchu.

W tym samym oknie można wczytać [symulację objazdu](examples/mission-motion.json). Na planie pojawi się tymczasowa przeszkoda i tor z łukami. Porównaj czas objazdu z czasem przejazdu po odczekaniu, liczbę postojów i modelowaną drogę zatrzymania. [Przykład poszukiwania z katalogiem](examples/mission-explore.json) pokazuje wynik po zmianie położenia przedmiotu. Wczytanie pliku z widokami wymaga przygotowania obserwacji i oznaczenia sprawdzonych miejsc.

Przykłady i profile jazdy są syntetyczne. Panel wysyła dane misji do skonfigurowanego API Venoma. Planer korzysta wyłącznie z już dostępnych podglądów. Nie otwiera kamer, nie rezerwuje pilota i nie uruchamia napędu.

### Modele pokoju · Quest i H40

Otwórz **Modele pokoju · Quest i H40** i wybierz budynek, poziom oraz pokój. Panel pobiera przypisane wersje map. **Odśwież modele** ponawia odczyt i usuwa punkty próbne. Zmiana pokoju czyści również poprzednie wyniki.

- Quest pokazuje obrys podłogi w osiach X i Z skanu oraz pole i obwód według źródła. Status **do weryfikacji** oznacza, że wymiary nadal wymagają sprawdzenia.
- Xiaomi H40 pokazuje etykietę pokoju. Niebieski obszar to największa spójna część. Ochra oznacza mniejsze części. Kliknij dwa pola albo wybierz je strzałkami i Enterem. Punkty A i B są opisane kolumną i wierszem oryginalnej siatki. Linia łączy pola tej samej strefy przez wspólne boki, z pominięciem otworów w etykiecie. Liczba pól do sprawdzenia obejmuje oba końce. Następne wskazanie rozpoczyna nową parę.
- Porównaj liczbę pól o nieznanej zajętości i pól z próbką trasy odkurzacza. Kreska oznacza niedostępne dane. Zero oznacza brak próbek wewnątrz wybranej strefy w odczytanej warstwie. Luki w śladzie pozostają lukami.

Linia w podstawowym widoku H40 służy wyłącznie do sprawdzenia spójności etykiety. Może przechodzić przez przeszkodę.

**Porównaj korytarze** oblicza osobne obszary dla środka każdego robota. Kolor niebieski odpowiada Riderowi Pi, żółty i linia przerywana Loonie. Wybierz pojedynczy profil, żeby zobaczyć jego obszar bez nakładania kolorów. Kliknij A i B lub użyj strzałek i Enter. Wynikiem jest długość proponowanej trasy albo przyczyna blokady. Kolejne kliknięcie ustawia nowe A. Zmiana skali kasuje wybór punktów. Przykładowe promienie wynoszą 14 i 11 cm. Z dodatkowym zapasem po 3 cm na stronę przykładowe szerokości wynoszą odpowiednio 34 i 28 cm. Korytarz wymaga dodatniego luzu.

- Quest sprawdza odległość od krawędzi podłogi oraz od czerwonych pól zajętych przez trójkąty skanu. Używa rastra 5 cm i wspólnego roboczego zakresu wysokości 2–40 cm. Skan może pominąć cienkie i przezroczyste przeszkody, niskie progi lub elementy poza tym zakresem. Przy braku siatki 3D widoczny jest komunikat o użyciu samego obrysu.
- H40 sprawdza granice etykiety i zarejestrowane przeszkody. Do porównania kształtu dopuszcza pola o nieznanej zajętości. Wybór 40, 50 lub 60 mm na pole pozwala sprawdzić wrażliwość wyniku na niepewną skalę. Żadna z tych wartości nie potwierdza wymiaru pola.

Każde źródło ma własne osie i własną parę A i B. Żadna z tych tras nie trafia do napędów. Do oceny przejazdu potrzebne są zweryfikowane relacje przestrzenne, bieżące obserwacje przeszkód, rzeczywiste wymiary robotów i odrębna próba każdego robota.

### Bieżące rozpoznawanie i mapa wycinka

1. Wybierz **Szukaj przedmiotu** i **Pobierz widoczny kadr** dla Xiaomi albo kamery wybranego robota. Potrzebny jest jeden aktywny podgląd ze znacznikiem RGB. Narzędziem **Przedmiot** zaznacz przeciwległe rogi charakterystycznego obiektu. Wybierz co najmniej 20 × 20 pikseli i ogranicz tło w prostokącie.
2. Sprawdź powiększony wycinek. Jeśli obejmuje głównie tło, zaznacz przedmiot ponownie. Przy zmianie kąta wybierz **Dodaj ujęcie** i zaznacz ten sam przedmiot widoczny z innej strony. Możesz dołączyć jeszcze jedno ujęcie. Pierwszy wzorzec określa strumień do analizy. Pozostałe mogą pochodzić także z drugiej kamery. **Ustaw jako bazę i wyczyść mapę** pozwala przełączyć kamerę lub sesję i zachować pozostałe wzorce. Ponowne zaznaczenie głównego przedmiotu lub pobranie nowej bazy przyciskiem **Pobierz widoczny kadr** usuwa dodatkowe wzorce.
3. Aby oglądać również mapę, wybierz **Wycinek podłogi**. Ten krok jest dostępny też przy zadaniu A → B, bez wskazywania przedmiotu. Wybierz fragment co najmniej 88 × 56 pikseli, zostawiając wokół niego nieruchome szczegóły pokoju. Następnie wewnątrz wycinka zaznacz **Próbkę wolnej podłogi** o rozmiarze co najmniej 8 × 8 pikseli. Najlepiej działa fragment o zbliżonym kolorze i fakturze.
4. Kliknij **Analizuj kolejne klatki**. Panel wysyła do API Vision pełne obrazy RGB wszystkich wzorców i nową klatkę. Pomija duplikaty oraz klatki nadchodzące podczas obliczeń. Numer nad bieżącym obrazem wskazuje analizowaną klatkę. **Zatrzymaj analizę** kończy wysyłanie. Analizę zatrzymuje również zamknięcie sekcji lub ukrycie karty. Po utracie obrazu wynik znika.
5. Pomarańczowa ramka wskazuje dopasowanie wyglądu. Obok wyniku znajdziesz numer najlepiej dopasowanego wzorca. Procent określa podobieństwo obrazów. Dwa kolejne zgodne wyniki w podobnym miejscu dają oznaczenie powtarzalności. Rozbieżne pozycje lub kilka podobnych obiektów powodują wycofanie ramki. Przy zasłonięciu, zmianie strony przedmiotu lub odbiciach szkła dopasowanie może zniknąć. Program nie dodaje wzorców samodzielnie.
6. Nakładka ma 11 × 7 pól w pikselach wycinka. Zielone pola przypominają próbkę podłogi. Czerwone oznaczają wyraźną zmianę lub dopasowany obiekt. Szare pozostają nieznane. Powrót z blokady lub niepewności do zieleni wymaga trzech zgodnych obserwacji. Utrata stałego tła unieważnia mapę. Program porównuje oświetlenie wycinka i otoczenia oraz ogranicza wpływ szumu na wzorzystym podłożu. Cienie i kompresja mogą nadal zmieniać kolory pól, a przeszkoda podobna do podłoża może pozostać niewidoczna.

Mapa obrazu jest niezależna od metrycznej siatki symulacji A → B. Nie przelicza pikseli na metry, nie łączy różnych kamer i nie steruje robotem. Dopasowanie wyglądu nie potwierdza tożsamości przedmiotu ani wykonania misji.

Przy szkle uwzględnij krawędź naczynia, podstawę i boczne kontury. Warto mieć osobne ujęcia z różnych stron. Krawędź stołu lub odbicie mogą się powtarzać w innych miejscach. Przy podobnych pilotach wybierz fragment zawierający odrębny układ przycisków. Gdy nie da się wiarygodnie rozróżnić kilku miejsc, wynik pozostaje niejednoznaczny.

## Run locally

From the module checkout with its Python dependencies installed, pass one UTF-8 JSON document on standard input. No running host is needed.

```sh
python -m scripts.mission preview < docs/examples/mission-preview.json
python -m scripts.mission preview < docs/examples/mission-search.json
python -m scripts.mission compare < docs/examples/mission-compare.json
python -m scripts.mission replay < docs/examples/mission-replay.json
python -m scripts.mission dispatch < docs/examples/mission-dispatch.json
python -m scripts.mission trace < docs/examples/mission-trace.json
python -m scripts.mission benchmark < docs/examples/mission-benchmark.json
python -m scripts.mission motion < docs/examples/mission-motion.json
python -m scripts.mission stop < docs/examples/mission-stop.json
python -m scripts.mission explore < docs/examples/mission-explore.json
```

The same operations are available to an authorized operator via JSON POST at `/api/vision/v1/missions/{operation}`. The requests are stateless. The maximum body is 12 MiB, or 64 KiB for dispatch. Handle 413 for a size violation, 415 for media type, 422 for rejected data and 429 for occupied analysis slots. The API does not enqueue a retry. The examples below use the same fields as the CLI.

### Read-only room evidence

Operator-only `POST /api/vision/v1/missions/room-evidence` takes the three identifiers `building_id`, `level_id` and `room_id` from the location catalogue. It checks the stored bindings and exact map digests, including references to older revisions. The response includes `binding_revision`, up to twelve independent sources, and `truncated`. If bindings change during the read, reload after HTTP 409. Each rejected source has a reason and contributes no geometry.

For a Quest floor, `outline` uses native X and Z in metres. For an H40 room label, `origin` gives the original column and row of the first crop cell. The grid marks the largest four-connected component with `o`, other components with `+`, and the remainder with `?`. The separate corridor preview may inspect this grid. It cannot mark fields free for the motion planner. `unknown_cells` counts unknown occupancy inside the label. `route_cells` counts distinct labelled cells containing recorded H40 points without interpolating between samples. A null count means that the route could not be assessed. Both `fusion_allowed` and `traversability_confirmed` are always false. A shared room name supplies no geometric registration.

### Room corridors

Operator-only `POST /api/vision/v1/missions/room-corridors` accepts up to 4096 bytes. Supply `room` with the three location IDs, `binding_revision`, the zero-based `source_index` from room evidence, and `map` containing that source’s `map_id`, `revision` and `sha256`. The server retrieves the stored geometry. Reload on HTTP 409. Invalid geometry, mismatched coordinate types and incomplete endpoint pairs return 422.

For H40 provide a hypothetical `h40_cell_m` (0.01–1.0) and optional integer [column, row] endpoints in the original grid. For Quest omit that scale and use [X, Z] endpoints in native metres. Without both `start` and `goal`, omit both to request masks only. `origin` marks the first cell centre and `step` is the spacing in native units. The optional `occupied` grid marks observed obstacles with `#`. Quest tests triangle intersection with complete vertical cell prisms in `mesh_band_m` from the same frame and source revision. Missing triangles cannot establish clearance.

Each robot profile reports its candidate mask (`o`), count, example radius and margin, status, reason and polyline. A* uses eight neighbours with edge clearance tests. A grid can miss narrow openings and the length is a geometric estimate without dynamics. Endpoints selected in the browser are cell centres. The API also supports off-centre Quest endpoints. Both confirmation flags stay false, including when a route exists. No camera-to-map transform or physical traversal is inferred.

### Live frame pairs over HTTP

Use operator-only `POST /api/vision/v1/missions/track` with `robot`, `reference` and `current`. Each image contains the exact Vision `frame_ref` and `rgb` as base64 JPEG or PNG without its data URI prefix. Supply `bbox` for recognition, `area` with `seed` for the grid, or both. All rectangles are [left, top, right, bottom] in original pixels with exclusive right and bottom edges. A pair must have distinct image digests, increasing sequence and capture time, matching dimensions and the same camera session. The adapter checks native identifiers if present.

With a primary `bbox`, the optional `gallery` array takes up to two objects with `frame_ref`, `rgb` and their own `bbox`. Each must be a distinct image from Xiaomi or the selected robot. The primary camera supplies the floor reference and the current frame. The other camera contributes appearance only. Keep the entire request within 12 MiB. On a match, `recognition.view_index` is zero for the primary reference, one or two for additional views. Otherwise it is null. Small targets receive additional proposals from local contrast after broad brightness changes are removed. A local projective fit must retain plausible geometry and matching details across the crop. For patches up to 96 pixels on the longer side, the three leading proposals also seed upright trapezoid searches. Rectified matches require strong agreement across the whole patch. Edge alignment, local contrast and its distribution across four quadrants help reject shared backgrounds or dissimilar button patterns. A plausible competitor can still veto a match even when it lacks sufficient detail to win. Ambiguity within a view or incompatible positions between views suppress the box. Adjacent images do not provide independent identity votes.

Pass the previous response unchanged as `previous` until the selection, gallery, or stream changes. The service validates the scope and returns `mode=advisory`, the current frame reference, optional `recognition` and optional `floor`. The client holds all history. A capture gap over 2500 ms resets continuity and floor recovery. For a coherent brightness shift on similar surfaces the grid can compensate for the change after checking the surrounding and distant background. A changed view still invalidates the grid. The grid uses `.` for visual resemblance, `#` for a blocking observation and `?` for insufficient evidence. This response is not a planner grid or a verified search observation. See [the HTTP tests](../tests/test_mission_tracking.py) for generated pairs, expiry and rejection cases.

## Interpret the results

| Operation | Input and interpretation |
| --- | --- |
| [preview](examples/mission-preview.json) | Use exactly one of `start` or `pose` and one of `goal` or `search`. Grid indices begin at zero in the upper left. A column is +x, a row is +y. Heading 0 is east, then clockwise in 45° steps. Specify an optional final heading on the goal. The rectangular grid can be as small as a single cell, up to 64 × 64. Only `.` is clear. Both `#` and `?` block travel. |
| [preview with search](examples/mission-search.json) | Provide a description, category, selected identity or catalogue ID, regions and up to 12 possible views. After each observation, supply a new start, updated time, actual visit coverage and fresh candidates. An explicit `verified` match needs a place. A specific item also needs a confirmed identity. The caller supplies verified recognition, frame provenance, coverage and clock alignment. An unreachable region remains unseen. Frames must come from Xiaomi or the selected robot. Conflicting locations or unresolved newer evidence can prevent a match. |
| pose | Use the `pose` object from [compare](examples/mission-compare.json). Camera intrinsics refer to the full frame. Supply measured floor correspondences and independent controls as [x metres, y metres, u pixels, v pixels]. The patch origin is (0,0) on the floor. Use an AprilTag 36h11 image as base64 JPEG/PNG or the decoded tag ID and ordered corners. Mount height, offset and angle are relative to the robot base. View revision, exposure, geometry and ambiguous solutions can invalidate an estimate. Residuals describe the supplied observations. |
| [compare](examples/mission-compare.json) | Compare a local plan, a corrected start, and a corrected start with additional obstacles. Register both grids to the same patch and time before use. The combined plan needs clear cells from both sources. Cost differences describe planned paths only. |
| patch | Replace `xiaomi_grid` in compare with `mask`, `mask_frame` and `mask_captured_ms`. Provide full-resolution strings of `.`, `#`, `?` for every pixel row at the pose exposure. Frame metadata must match `pose.frame`. This projects a supplied mask. It does not infer a floor mask from RGB. Use `?` for occlusion, including the robot. The conservative pixel bounds can also exclude adjacent cells. A masked start can block the combined route. |
| [replay](examples/mission-replay.json) | Check an ordered A→B log of observed cells, local status and optional grid replacements. Each new map takes effect at the reported position. A route change preserves the goal. A stop request or a broken session ends the replay. A goal needs two successive fresh stopped observations in the correct cell and orientation. For pose-based starts include the same view and tag in every observation. An incomplete record cannot establish arrival. |
| [dispatch](examples/mission-dispatch.json) | Select one ready robot for the goal while treating the other as stationary. Both positions must be confirmed. Mark shared passage cells explicitly. Unknown passage ownership excludes them from both plans. This is a calculation on one revision and does not acquire a lock. |
| [trace](examples/mission-trace.json) | Use one clock and one session per run. Input spans cover the entire interval with explicit unknown gaps. Distance and movement come from observations. A stop can have several causes. The unknown stop fraction is relative to all stopped time. The unobserved fraction is relative to elapsed time. Quantiles use nearest ranks. |
| [benchmark](examples/mission-benchmark.json) | Evaluate predicted grids against labelled ground truth. Matching robot and scene IDs require the same start, goal, profile and reference. Each edge and the stationary disk must clear the reference obstacles. A false admission disqualifies that variant for the robot even if another safe route to B exists. Count false blocks separately. |
| [motion](examples/mission-motion.json) | Supply acceleration, braking, lateral acceleration, latency, minimum radius and turn capabilities for this scenario. Compare waiting at A with avoiding a cell occupied until a known time. Inspect the selected tangent arcs, pivots, velocity and stop distance. A search deadline also applies to the resulting travel time. A missing candidate does not prove that the patch is physically impassable. |
| [stop](examples/mission-stop.json) | Audit a single terminal event against a trace of independently observed intervals. For a loss trial put the loss timestamp in the single stop_requests_ms entry. Supply total relative clock uncertainty, maximum latency, maximum distance and minimum hold time. Count a whole interval crossing the trigger towards the travel bound. A resumption violates the trial. A gap, an executor-only observation or unverified local protection prevents a positive result. For Loona document the same pilot session, pre-trial stop and reservation through the trial or loss event. |
| [explore](examples/mission-explore.json) | Send an empty search history, current start, immutable catalogue snapshot and a chronological inspection log. Use Vision frame references with track boxes, assessed time, image quality and camera state. Rectangles are in original image pixels. Mark independently reviewed regions and any masks inside them. Only a fully visible reviewed region from a qualified visit counts as checked. An identity claim requires a review tied to the current track. A catalogue match also requires a confirmed association and the active revision. |

### Local files and offline coordination

These utilities have no HTTP endpoint. Run them in a local directory with access to the relevant files. Use one fresh SQLite file for each independent replay and share it between all clients of that replay.

```sh
python -m scripts.mission_fleet replay.sqlite3 < docs/examples/mission-reserve.json
python -m scripts.mission_fleet replay.sqlite3 --status
python -m scripts.mission_archive /path/to/registry.sqlite3
HF_HUB_OFFLINE=1 python -m scripts.mission_reference /path/to/archive
HF_HUB_OFFLINE=1 python -m scripts.mission_survey /path/to/burst /path/to/review.json
python -m scripts.mission_pairs /path/to/paired-burst /path/to/pair-review.json --max-gap-ms 100
```

The survey reads a private `manifest.json` with 3–60 distinct `xiaomi/rgb` samples. Each sample has a relative `file`, `sha256`, byte count `bytes`, `width`, `height`, `source` and an increasing timezone-aware `received_utc`. Keep the archive and reports local. The [survey contract](../venom_module_vision/mission_survey.py) binds manual annotations to the first image SHA-256. Use original [x, y] pixels for all points.

- Set `reference_sha256` and at least six well-spread, textured background `anchors`. A lost track or drift above two pixels rejects the burst.
- Provide a convex `region`, named convex polygons under `exclude` and named endpoint pairs under `probes`. Mark occlusions, robots, furniture and uncertain edges independently. Split non-convex exclusions into convex pieces.
- The result checks each rasterized line against the intersection of all floor or all rug observations, excluding a two-pixel boundary. Distances are measured to the nearest unsupported pixel in the image. No camera calibration, exposure clock or footprint is inferred. Never import these masks as confirmed free cells.

#### Comparing two stationary views

Use a private [paired archive](../scripts/mission_pairs.py) with 1–300 distinct samples per camera. Record `created_utc`, `exposure_clock_verified` and `samples` in `manifest.json`. Use the survey sample fields plus `host_monotonic_ns` from the same receiving host, `source_headers` and `frame_metadata`. Preserve the native Rider stream identity, sequence, timing, transform, encoded dimensions, hash and explicit stale and placeholder flags. Keep the two sources separate as `rider/rgb` and `xiaomi/rgb`. Each stream needs increasing receipt times.

In the [review](../venom_module_vision/mission_overlap.py), set `rider` and `xiaomi` to objects containing the first frame's `reference_sha256` and their own background `anchors`. Supply `landmarks` on a single plane. Each entry has a string `group` and two original pixel pairs, `rider` and `xiaomi`. Use at least five distinct physical features spread over the patch. Assign all corners of one feature to the same group. Keep four or more well-distributed points after removing any group.

The utility excludes untrackable or unusable frames, maximizes the number of ordered pairs within the receipt tolerance and minimizes their total absolute time gap without reuse. The overlap check uses the two annotated references only. It fits each direction separately, then withholds each feature in turn. Both fit and withheld errors must stay within two pixels in both destination images to pass this diagnostic. Even a pass cannot establish scale, clock synchronization, pose or clearance. The report exports no transform to the planner.

[The reserve example](examples/mission-reserve.json) supplies both stationary robots, the patch revision and passage cells. Reuse its session and clock. Each accepted event increments the version. Send the latest version as `expected_version`, advance both evaluation and capture times in milliseconds, and update the observed positions in the scene. The ledger serializes writes for the whole fleet. An obsolete version or foreign session cannot take over.

- `observe` requires a stationary peer, fresh poses and consistent geometry. Tracking loss, an impossible jump or a broken sequence holds the reservation. Send `lost` explicitly when observations stop.
- `release` needs two successive fresh observations of both robots stationary in matching poses with their full footprints outside the free passage. Check both evaluation intervals and worst-case exposure intervals against the 250 ms replay limit.
- `--status` only reads the last recorded state. The ledger advances on events, has no live timer, and never authorizes hardware. An offline reservation does not acquire a pilot session or protect a real doorway.

The archive inventory opens a Rider sample registry in read-only mode. Executor snapshot intervals measure the spacing of host receipts. They cannot establish actual movement, braking or controller timing. The reference utility accepts an RGB manifest or a session summary with paired windows. It checks files and computes image-space floor fractions using the cached CPU SegFormer model. The score cutoff and erosion are diagnostic. No candidate pixel becomes a verified free cell.

### Static two-camera diagnostic

Run `HF_HUB_OFFLINE=1 python -m scripts.mission_joint ARCHIVE STATIC_REVIEW REFERENCE NEW_LAYERS.npz` with the local segmentation weights. Store stdout as a private JSON report. Use a new path for the output layers. This reads files only and never connects to a device.

- Extend the paired review with `rider_exclude` and `xiaomi_exclude`, each a list of convex polygons in the respective reference image. Include occlusions and ambiguous boundaries. An empty list means no manual exclusions. Supply the original version 1 `visual_reference_only` data object from the existing Rider image reference, including its revision and measured values. The saved field `markers` contains historical [distance in cm, normalized image row] samples. There is no physical target to place. The archive must match the reference dimensions and have no rotation or flip.
- At least three pairs must survive. For each camera the tool intersects each surface class across its paired frames. It compares classes on the Xiaomi pixel grid using the full fit and every leave-one-feature-out fit. A projected sample needs support from its enclosing Rider pixels across all fits. Outside the shared footprint the label is unknown. Inside it, exclusion takes precedence and an unstable class stays unknown. The JSON maps label names to integers and includes the archive and NPZ checksums.
- The diagnostic heading is the projection of a bottom-to-top segment of the central Rider column supported by the views. The principal point is assumed to be centered. Angles increase clockwise from image right in Xiaomi. Reported spread describes sensitivity to omitting features. A rejected fit can still yield a direction for inspection.
- `forward_cm` interpolates reciprocal forward distance between stored rows. Each projection must remain in the recorded lane and row interval. It assumes the reference posture. `sensitivity_min_cm` and `sensitivity_max_cm` include alternate projections and reciprocal-distance line fits with and without each historical sample. These values do not bound physical error. NaN indicates an unavailable estimate. The layer can contain single-camera surface candidates. Inspect `labels` separately.
- A camera can see a rug even where another object covers part of it. A flat surface label, visual direction or estimated range cannot establish collision clearance, body pose or synchronized exposure. No layer is a free-space grid. Do not send it to the motion API.

#### Low-light comparison and stationary IMU support

Add `--compare-visibility` to run a second Rider segmentation on exactly the same retained pairs. The main result uses a fixed tone curve and bilateral denoising for usable low-light images only. The `baseline` report and `baseline_*` layers retain the standard pipeline, which already includes its own low-light adjustment. The original image governs exposure, clipping, checksums and registration in both cases. The visibility medians refer to the unmodified RGB and the new model input. They are 8-bit image levels. Xiaomi is processed once.

Add `--posture ARCHIVE/posture.json` to require stationary evidence. Keep the sidecar private. It contains `manifest_sha256` for the exact manifest bytes and `observations` in host receipt order. Each observation contains the following fields.

- `sent_ns` and `received_ns` bracket a fresh telemetry request on the same host monotonic clock as the frames. `server_time` is the Pi reply time in epoch seconds.
- `xgo` is the matching v1 telemetry device record with instance, firmware, source, UART owner, validity and `sensor_quality.sensors` for roll, pitch and yaw. Preserve original units, timestamps and per-axis validity. The angle interpretation applies only to the R-1.1.6 motion-executor profile. Yaw has no known offset to either image.
- `safety` contains the contemporaneous control snapshot fields `instance_id`, `state`, `moving`, `simulated`, `stale`, `observed_at`, `actuators` and the operator height and posture intervention versions. Keep authentication, network addresses and control credentials out of the sidecar. Unchanged settings cannot prove physical height or balance.

The tool bounds relative clock drift using request intervals and projects each axis timestamp from nearby requests within 500 ms, allowing up to 3% relative rate difference. The frame proxy is its host receipt minus reported frame age. The complete observation interval must lie within 250 ms of this proxy and the axis timestamps must span at most 250 ms. These are replay heuristics. Neither the frame proxy nor the Xiaomi receipt measures exposure time.

A missing time match removes the entire pair from **both** variants. Check `rejected_posture`, `pairs` and `posture.frames`. Require three retained pairs and three distinct matched measurements per axis. The stationary check includes intermediate observations and rejects changing context, invalid telemetry or angular spread above 2°. Repeated readings do not increase the count. Physical posture, metric calibration and clearance remain unverified even when the retained subset is stable. Without the sidecar, no IMU support is inferred.

### Conditional ground coordinates from camera heights

Run from the Vision checkout after the stationary joint analysis. Supply the same manifest, posture sidecar, joint report and NPZ. Use new output paths for every run. Keep the images, measurements and results local.

```sh
python -m scripts.mission_ground "$D/manifest.json" "$D/joint.json"   "$D/joint.npz" "$D/window_posture.json" "$D/lines.json"   "$D/ground.npz" > "$D/ground.json"
```

The line file is a JSON object with the following fields. Use image pixels in the original views with the origin at top left. Each segment is a list of four coordinates `[x1, y1, x2, y2]`.

- `xiaomi_sha256` and `rider_sha256` identify the reviewed images. Both must occur among retained frames. `xiaomi_height_cm` specifies the current optical centre height in centimetres.
- `xiaomi` contains `frame_size` as width and height, two perpendicular sets of parallel floor edges, `floor_a` and `floor_b`, and upright edges in `vertical`. Use at least three segments per family. The fit assumes a centred pinhole, square pixels and negligible distortion. Single-line omissions measure sensitivity to line selection.
- `rider` contains at least three `verticals` and exactly two `parallel_edges` along one stripe on the floor. The vanishing direction and upright edges constrain tilt. Positive pitch looks down. Positive roll slopes the horizon down towards image right.

The historical lowest-pose reference bounds a search over focal lengths using three assumptions about distance origin and lane width. At each focal length, intersect both sets of landmark rays with the floor at the supplied heights. Fit a proper planar rotation and translation, then redo the search with each landmark group held out. Heading is positive towards Xiaomi's right from its forward direction. It describes the projected optical axis. The IMU has its own yaw origin. A separate free-scale fit tests height sensitivity and never changes the map. Group omissions reuse the same scene lines. The errors quantify internal consistency only.

The output arrays use the Xiaomi image grid. For shared rug or floor pixels only, `xiaomi_right_cm`, `xiaomi_forward_cm`, `rider_right_cm` and `rider_forward_cm` express both estimates relative to the floor directly beneath the Rider camera. `difference_cm` is the planar distance between those estimates. They share the landmark fit. Unsupported pixels remain NaN. Inspect the blockers, held-out errors, line sensitivity and assumed posture before interpreting any values. The outputs are always diagnostic and provide no movement clearance.

### Offline distortion and camera mounting checks

Use `mission_optics.review_lens(training, validation)` separately for each camera and image mode. Both inputs contain pairs of a grayscale uint8 image and approximate edge segments in source pixels. Select rigid, straight objects at different radii. Keep other views for validation. The function samples real gradients, rejects discontinuities and checks whole-edge omissions. Reused frames and mixed dimensions are invalid. The single division coefficient uses radius normalized by half the image diagonal. A rejected fit returns zero as `selected_k`. The fitted `k` remains available for explicit offline comparisons.

Apply the same coefficient to landmarks with `mission_distortion.undistort_points` and to source frames with `undistort_image`. The latter retains the original canvas. Pixels outside source support remain unknown. Use `mission_optics.scene_models` to refit line geometry after correction at a fixed Rider focal prior. Use `pan_transfer` with unique, matched scene points and separate test targets only when testing the fixed-centre rotation assumption. Check the residual and the ground positions as well as `floor_spans`. Matching spans can hide a common translation.

Pass stationary reports with image angles and contemporaneous IMU medians to `mission_mount.estimate_mount`, indexed by distinct recording IDs. The reported rotation assumes a body convention and mounting yaw. Review the alternative axis signs and yaw hypotheses. Two nearly identical postures cannot establish the transform. Tilt alone cannot establish translation. These diagnostics never update device settings, approve distances or mark cells as traversable.

### Model limits

A* minimizes modelled travel time with straight forward steps and in-place turns. The circular profile must enclose the entire rotating body, with additional clearance for uncertainty and braking. Units are metres, seconds and milliseconds as indicated by field names. The discrete preview omits acceleration, latency, waiting and slip. The separate motion simulation models acceleration, braking, delay and one temporary obstacle. It compares a limited set of geometric candidates without slip or tracking feedback. Its maximum stop distance is an estimate based on peak speed, latency and constant braking. Supply a sufficient margin independently. The replay checks discrete progress along the proposed cells. It does not verify continuous dynamics, measure braking or certify a motor controller. All evidence, motion profiles and thresholds need independent validation before any hardware evaluation.
