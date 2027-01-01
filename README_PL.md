# Venom Vision

[Wyniki kamer i prace do wznowienia](docs/field-checks-pl.md)

[English](README.md) · [Adaptery](docs/adapters.md) · [Modele](docs/models.md) · [Śledzenie](docs/motion.md) · [Wydajność](docs/performance.md) · [USB RGB + IR](docs/usb-ir.md) · [Pomiar z Questa](docs/calibration.md#native-quest-3-capture) · [Xiaomi](docs/providers.md#xiaomi-through-smart-life)

[Planowanie misji, rozpoznawanie przedmiotu i mapa wycinka na żywo](docs/missions.md)

Podgląd misji obejmuje korytarze Ridera Pi i Loony z modeli Quest i H40, rozpoznawanie z kilku ujęć oraz aktualizację siatki obrazu. [Stan realizacji i odbioru](docs/missions.md#implementation-and-deployment-status) przedstawia dostępne funkcje i pozostałe próby na urządzeniach.

Moduł rozpoznaje obiekty, dzieli obraz na obszary, analizuje głębię i uwzględnia ruch kamery. W symulacji można porównać do czterech źródeł, zatrzymać odtwarzanie i przechodzić klatka po klatce. Otwiera zdjęcia JPG i PNG oraz pliki MP4 i WebM obsługiwane przez przeglądarkę. Przeglądarka pobiera próbki co 200 ms nagrania i przesyła wybrane klatki do skonfigurowanego API Venoma.

W zakładce **Symulacja i pliki** przyciski źródeł uruchamiają symulację. Dostępne są Xiaomi C500 Pro, USB RGB, USB RGB-D z podczerwienią, stereo Questa, Rider-Pi, Loona, zdekodowany obraz IP i nagrania. Adaptery przyjmują gotowe klatki w pamięci. Smart Life obsługuje obrót kamery, XR dostęp do kamer gogli, a moduły robotów odpowiadają za napęd. Vision nie wysyła poleceń ruchu.

## Kalibracja pomieszczenia miarką

W Vision otwórz **Kalibrację pomieszczenia**. Zacznij od świeżego zdjęcia Xiaomi przy nieruchomej głowicy i zachowanych ustawieniach obrazu. Zapisz znane ustawienia i potwierdź pozycję głowicy. Zaznacz cztery narożniki dywanu, podaj jego szerokość i długość w cm. Opcjonalnie skalibruj również płaski front szafki. Historyczne ujęcia są pomocnicze przy podpowiadaniu punktów, a kreator pracuje na nowej fotografii.

Wybierz Ridera lub Loonę z dostępnym podglądem. Zaznacz charakterystyczne miejsce na nowym zdjęciu dywanu i drugi punkt wyznaczający kierunek robota, oba wewnątrz prostokąta. Ustaw robota ręcznie, kierując go w stronę szafki. Zmierz w cm prostopadłą odległość przedniego środka obrysu robota na podłodze od rzutu frontu szafki. Wykonaj zdjęcie z robota i dopiero na nim potwierdź narożniki frontu. Wymiary szafki i dywanu wpisujesz raz. Jeśli na zdjęciu zamiast szuflad widać prawe drzwiczki, wybierz ten front i zaznacz jego cztery narożniki. Podaj osobno szerokość drzwiczek, przy wspólnej wysokości i płaszczyźnie obu frontów. Wartość pozostaje w zapisanym profilu, na zdjęciu, w wynikach oraz w eksporcie pomiarów. Dodatkowy wymiar E–G (zapisz odległość przed wskazaniem punktów) lub wysokość szczeliny szuflad oraz opcjonalna miarka w kadrze służą kontroli pomiarów. Możesz poprawić pomiary, powtórzyć ujęcie i usunąć stanowisko lub szkic. Odległość od szafki jest zapisywana jako zmierzona wartość referencyjna stanowiska.

Widok **USB · wzornik i optyka** pozostaje dostępny dla kalibracji optycznej. Profil naturalny dotyczy konkretnego ujęcia i płaszczyzny, a mapy oraz głębia mają niezależne kryteria odbioru. [Kontrakt kalibracji naturalnej](docs/calibration.md#natural-room-calibration).

## Jakość obrazu i śledzenie

Panel podaje medianę jasności w skali 0–255, stan oświetlenia, użycie korekcji i liczbę odrzuconych detekcji. Przy zbyt ciemnym lub prześwietlonym obrazie nie można potwierdzić nieobecności obiektów. Oryginalny obraz służy do pomiaru ruchu i głębi. Korekcja jasności dotyczy rozpoznawania i segmentacji.

Przesunięcie ramki wymaga potwierdzenia zmianą treści obrazu. Przy jednej brakującej detekcji nieruchomy obiekt może odzyskać ID po porównaniu obu sąsiednich klatek. W czasie przerwy panel nie rysuje zastępczej ramki. Identyfikator ma znaczenie tylko w bieżącej sesji i nie potwierdza poprawności nazwy obiektu.

## Uruchomienie

1. Umieść repozytorium w `modules/venom-module-vision`. Użyj środowiska Venoma z Pythonem od 3.13 i zależnościami z `pyproject.toml`. Do analizy semantycznej potrzebne są dodatkowo grupa `models` i lokalne wagi opisane w dokumentacji modeli.
2. Do istniejącej listy `API_OPTIONAL_MODULES` dopisz po przecinku `manifest:/home/ubuntu/venom/modules/venom-module-vision/module.json`. Przy innej lokalizacji dostosuj ścieżkę bezwzględną. Ustaw `NEXT_PUBLIC_FEATURE_VISION=true` przed przygotowaniem frontendu.
3. W katalogu `web-next` głównego Venoma wykonaj `npm run prepare`, przebuduj frontend i przeładuj API zgodnie z procedurą hosta. Panel znajduje się pod `/vision`. Domyślnie moduł jest wyłączony.

## Obraz na żywo

Otwórz **Venom Vision → Na żywo** pod adresem `/vision`. Siatka rozróżnia dostępność urządzenia, włączenie kamery i świeży podgląd. Kamerę Xiaomi skonfigurowaną w Smart Life oraz zarządzaną kamerę USB RGB/IR można włączyć na jej karcie. Ten sam dostawca obsługuje Vision i Smart Life, a zamknięcie panelu odłącza odbiorcę. Status pochodzi ze zdarzeń WebSocket, z awaryjnym odczytem cache w widocznym panelu. Przycisk **Odśwież kamery** jawnie sprawdza znane urządzenia. Panel nie uruchamia sesji pilotów robotów.

Nad siatką wybierz domyślny tryb obrazu, a na karcie źródła ustaw własny model lub wybierz tryb domyślny. Tryb surowy pomija w Vision analizę, wyznaczanie głębi i śledzenie. Opcja „Analiza · według źródła” respektuje model wskazany przez nadawcę. Ustawienie obejmuje wszystkie sesje danego źródła. API zapisuje wybór w `~/.config/venom/vision-live.json`. Pliki, zaufane automatyzacje i ustawienia na urządzeniach działają niezależnie.

Aby skorzystać z istniejącego podglądu, w drugiej karcie tej samej przeglądarki, pod tym samym adresem Venoma, otwórz Smart Life, Pilota, Rider-Pi, Loonę lub Venom XR. Uruchom podgląd i naciśnij **Vision**. Panel pobiera klatki z istniejącego obrazu i wysyła po jednym JPEG do `POST /api/vision/v1/live`. Pozostałe karty tej samej witryny mogą odbierać wyniki przez BroadcastChannel. Zamknięcie podglądu lub wyłączenie Vision kończy udostępnianie. Samo otwarcie zakładki nie uruchamia kamer. Śledzenie w Xiaomi wymaga wyboru obiektu w Smart Life lub Pilocie. Gogle mają własną nakładkę XR. Ich przeglądarka nie współdzieli kart z PC.

Siatka mieści do 12 podglądów na żywo, w tym do czterech połączonych kodem. Możesz powiększyć obraz lub zaznaczyć **Tylko dostępne**. Wygasłe obrazy są usuwane niezależnie. W natywnym panelu Quest wybierz analizę bez publikowania, widok prywatny z tymczasowym kodem albo udostępnianie operatorowi. Widok operatora pojawia się automatycznie w Vision i Smart Life. Prywatny kod wprowadź w Vision, które przechowuje go do zamknięcia widoku na żywo. Zatrzymanie sesji gogli usuwa podgląd, a po utracie transportu ostatnia klatka wygasa po 2,5 s. Starszy klient XR zachowuje dotychczasowe połączenie kodem. [Protokół Questa](docs/providers.md#native-quest-camera).

W ustawieniach kamery Quest aplikacja natywna pozwala wybrać stereo 640 × 640 lub 1280 × 1280 oraz konfigurowalny algorytm CUDA/CPU. Osobna aplikacja [Venom Quest Scan](https://github.com/mpieniak01/venom-module-xr/tree/main/quest-scanner) dostarcza natywną głębię Environment Depth, RGB i pozę. Po jawnej zgodzie w goglach sekcja **Pomiary Quest** w Vision i Smart Life pozwala zatrzymać lub wznowić każdy udostępniony pomiar oraz wszystkie jednocześnie. Gogle muszą potwierdzić zmianę pomiarów w ciągu 12 sekund. Po przekroczeniu czasu wymagana jest nowa lokalna zgoda. Zatrzymanie potwierdzają gogle; śledzeniem systemowym i uśpieniem zarządza ich system. Zobacz [protokół dostawcy](docs/providers.md#quest-environment-observations) i [ograniczenia kwalifikacji](docs/field-checks-pl.md#kamera-quest-i-natywna-głębia).

Zgodne moduły Loona i Rider udostępniają sterowanie kamerami w obu panelach. Zmiana prywatności Loony wymaga zatrzymanego, zarezerwowanego pilota. Wyłączenie kamery lub mikrofonu zamyka wspólną sesję mediów. Rider korzysta z natywnego potoku kamery na Pi. Dostępność urządzenia, włączenie pomiarów i świeży obraz mają odrębne stany.

Dla [USB, RTSP i pakietów](docs/providers.md) uruchom dostawcę z opcją `--remote`. Wprowadź tymczasowy kod podglądu na stronie `/vision`. API przechowuje ostatni udostępniony wynik w pamięci do 2,5 s. Odczyt przez `POST /api/vision/v1/view` wymaga nagłówka `X-Vision-View`. Analiza na żywo wymaga obrazu RGB. Profil automatyczny dobiera lokalny SegFormer, a przy braku wag używa HOG. Zmienna `VISION_DEVICE` obsługuje `auto`, `cpu` i `cuda`. Pomiar odległości przez stereo lub RGB-D wymaga [kalibracji](docs/calibration.md). Opcjonalny [backend CUDA libSGM](docs/calibration.md#optional-cuda-stereo-matcher-libsgm) pozwala konfigurować algorytm stereo i automatycznie przechodzi na CPU po awarii GPU. Jeden obraz z WebXR nie wystarcza do pomiaru stereo.

Reguły Smart Life mogą odbierać metadane od zaufanych dostawców. Ustaw wspólny, prywatny `VISION_AUTOMATION_TOKEN` o długości co najmniej 32 znaków ASCII w środowisku API i dostawcy USB, Xiaomi lub RTSP. Uruchom dostawcę z `--automation`. Zachowaj sekret poza przeglądarką. Podglądy paneli, symulacja i pliki nie uruchamiają reguł.

## Jak odczytać wyniki

- `demo` wykrywa kolorowe pola. Do zdjęć i filmów wybierz `segformer` albo `scene`. Profil `hog` wykrywa sylwetki ludzi. Profil `depth` szacuje głębię na podstawie pojedynczego obrazu.
- Odległość w metrach wymaga wyrównanej mapy głębi albo skalibrowanej pary stereo. Brak pomiaru pozostawia pustą wartość. Kolory głębi z AI służą do porównań. W symulacji odległości dotyczą wyłącznie wygenerowanej sceny.
- Identyfikator obiektu służy do kojarzenia kolejnych klatek w ramach jednej sesji. Utrata punktów odniesienia lub skok pozycji kamery przerywa śledzenie. Pole `center_offset` określa przesunięcie środka obiektu względem środka kadru.
- Dodatkowe strumienie wymagają własnych znaczników czasu na wspólnym zegarze. Maksymalna różnica między nimi i obrazem RGB wynosi 35 ms. Parametry i ograniczenia udostępnia opis [API i testów](README.md).

API profili detekcji udostępnia pamięć obiektów W1 w polu
`diagnostics.object_states`. Ostatnia potwierdzona obserwacja zachowuje swój
czas i pozycję podczas zaniku detekcji. Odczyt między klatkami wymaga klucza
z wyniku analizy oraz nagłówka `X-Vision-Memory` w żądaniu
`POST /api/vision/v1/object-states`. Dane wygasają z czasem i pozostają
oddzielone według źródła, sesji, profilu i kanału analizy. Nakładki i reguły
Smart Life nadal korzystają z bieżących detekcji. Szczegóły w
[kontrakcie API W1](docs/motion.md#http-contract).

Badania offline nad porównywaniem obrazu między kamerami opisano w dokumentach [V21 – szczegóły przestrzenne pierwszego planu](docs/V21_SPATIAL_EVIDENCE.md), [V20 – widoczne maski i dowody z pierwszego planu](docs/V20_PARTIAL_EVIDENCE.md), [V19 – odzyskiwanie konturów i stabilność masek](docs/V19_CONTOUR_STABILITY.md), [V18 – odzyskiwanie masek](docs/V18_ADAPTIVE_MASKS.md) i [V17 – selektywne przekazanie obserwacji](docs/V17_BUDGETED_HANDOFF.md).

[Wymiana map przestrzennych](docs/spatial-map.md) umożliwia import, przegląd i aktywację wersjonowanych map przez operatora. Każda warstwa zachowuje pochodzenie i jawny status kwalifikacji.

[Kontekst przestrzenny M11/M12](docs/perception-planning.md#stored-world-context-m11m12) przedstawia zapisane mapy, powiązania pokoi, dowody lokalnej kalibracji oraz pamięć obserwacji w panelu i prywatnym czacie operatora.

M15 obejmuje [weryfikację transformów mobilnych](docs/mobile-transforms.md) i [diagnostykę utrzymania statycznej siatki zajętości](docs/map-maintenance.md).

## Weryfikacja bez sprzętu

W środowisku Venoma wykonaj w katalogu modułu `python -m pytest -q tests`. Zmienna `VISION_TEST_LOCAL_MODELS=1` wymusza sprawdzenie obu lokalnych modeli. Polecenie `python -m scripts.check_host` sprawdza rejestry Venoma i panel w Chromium z odizolowanym API. Wymaga zależności frontendu i FFmpeg z libvpx. Po zakończeniu zamyka tymczasowe API i zostawia podgląd w `test-results/panel.png`.


Rozpoznawanie robotów porównuje obraz z lokalnymi wzorcami zapisanymi przez `save_reference(label, rgb, bbox)` w `~/.local/share/venom/vision/robots`. Wynik określa podobieństwo do zapisanego widoku. Samo dopasowanie nie potwierdza tożsamości urządzenia.

[Sesje skanowania przestrzeni i instrukcja operatora](docs/scan-operator.md) obejmują H40, Quest, RGB-D, zapis map i dopasowanie na punktach kontrolnych. [Kontrakt sesji](docs/scan-sessions.md).
