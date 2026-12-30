# Vision — wyniki kamer i prace do wznowienia

[English](field-checks.md) · [Moduł Vision](../README_PL.md)

Stan z 21 grudnia 2026 r. Po każdej próbie dopisz datę, wersję, liczbę próbek i wynik. Lokalny raport znajduje się w `test-results/vision-cameras-2026-12-21.md`. Poniższe dane pozwalają wrócić do pracy także bez tego katalogu.

## 13G–14B — Rider-Pi, Loona i Quest 3, 21 grudnia 2026

Roboty na postoju. Z każdej kamery pobrano 70 + 24 klatki w dwóch osobnych sesjach. Mediany jasności Ridera wyniosły 38 i 36, Loony 6 i 6 w skali 0–255. Oba źródła zgłosiły słabe światło. W pierwszej serii podgląd Loony raz zwrócił 503 podczas rozruchu.

Z pierwszej klatki każdej kamery zapisano lokalny wycinek drugiego robota przez `robot_identity.save_reference` w `~/.local/share/venom/vision/robots`. Zmienna `VISION_ROBOT_DIR` wybiera katalog wzorców. Pełne klatki usunięto po próbie. Na pozostałych 69/69 oraz 24/24 klatkach z każdej kamery dopasowano właściwy wzorzec widoku. W drugiej sesji pominięto detekcję nr 11 na wejściu trackera. Pozostałe 23 obserwacje zachowały jedno ID. Test ruchomego celu po jednej przerwie wykonano syntetycznie.

Aplikacja Venom XR 1.1 zainstalowana przez USB. W Quest Browser na fizycznym Queście 3 uruchomiono kod HUD z lokalnym testowym API i odtworzono po jednej rzeczywistej klatce. Programowe wskazanie i anulowanie celu dało odpowiednio 907 i 1944 piksele różowego obrysu przed anulowaniem. Cel Loona z kamery Ridera dał w symulacji 12% do przodu, cel Rider-Pi z kamery Loony dał STOP. Napędów nie podłączono do regulatora. Symulacja pętli zamkniętej osiągnęła 1,2–1,3 m dla obu stron startowych.

**Próba z poruszającą się książką.** Po włączeniu światła zebrano po 215 różnych klatek. Jasność medianowa Ridera wyniosła 24, Loony 0 (73% niemal czarnych pikseli). Wzorzec Loony znaleziono na 161 klatkach Ridera, wzorzec Ridera na 167 klatkach Loony. Roboty były częściowo zasłaniane. SegFormer nie sklasyfikował książki. Na Riderze użyto tekstury okładki z klatki 71 (od zera), wycinka 116,84–169,152, TM_CCOEFF_NORMED od 0,5 i ramki całej książki 66 × 89 px. Tracker uzyskał 128 obserwacji w 4 śladach, najdłuższy 74. Ruch 48 razy, bezruch 3, nieustalone 73, nowe 4. W osobnych odtworzeniach po usunięciu detekcji 70 zachował ID, po usunięciu 100 zmienił je. Obraz Loony nie wystarczył do potwierdzenia ruchu książki.

- [ ] Powtórzyć z oświetleniem przedniej strony celu i innym kątem. Sprawdzić odzyskiwanie ID przy niskim kontraście.
- [ ] Po przeładowaniu głównego API sprawdzić w immersyjnym WebXR prawy wskaźnik Touch, Y na lewym kontrolerze i anulowanie przez B.

## 13A–13F — Rider-Pi i Loona, 21 grudnia 2026

Próba na postoju. Porównano działające API sprzed zmian z osobnym procesem lokalnego Vision po zmianach. Każda wersja otrzymała te same 48 różnych klatek JPEG z każdej kamery przez `POST /api/vision/v1/live` z profilem SegFormer. Sprawdzono zgodność źródła, sesji, numeru i czasu próbki. Czas próbki dotyczy pobrania obrazu na hoście. Wyniki w `test-results/final13.json` zawierają statystyki, bez zdjęć.

| Pomiar | Rider-Pi | Loona |
|---|---:|---:|
| Czas serii | 12,09 s | 10,14 s |
| Jasność, mediana 0–255 | 22 | 0 |
| Piksele niemal czarne, mediana | 0,01% | 74,14% |
| Klatki z automatyczną detekcją przed → po | 48 → 45 | 48 → 0 |
| Wskazania ruchu obiektu przed → po | 58 → 0 | 37 → 0 |
| Utraty śledzenia tła przed → po | 1 → 0 | 22 → 0 |
| Mediana inferencji po zmianie | 19,39 ms | 21,22 ms |

Wskazania liczone są dla obiektów, więc może ich być więcej niż klatek. U Loony wszystkie 156 propozycji zostało odrzuconych. Model przypisywał m.in. klasę budynku prawie całemu obrazowi pokoju. Brak ruchu w tej części wynika z braku zaakceptowanych detekcji. U Ridera pozostało 78 detekcji, 36 identyfikatorów i jedna ocena ruchu samej kamery. Najczęstsza etykieta to `refrigerator`. Brak ręcznej adnotacji klas i podstaw do wyliczenia trafności. Żadna kamera nie rozpoznała automatycznie modelu drugiego robota.

**Śledzenie oddzielone od klasyfikacji.** W kadrze Loony wskazano Ridera (230, 288, 294, 384 przy 640 × 480), w kadrze Ridera Loonę (132, 121, 168, 164 przy 320 × 240). W tej próbie wycinek pierwszej klatki służył do wyszukania położenia w kolejnych obrazach przez OpenCV TM_CCOEFF_NORMED z progiem 0,75. Współrzędne przekazano do Tracker. Na obu kamerach 48/48 dopasowań, po jednym ID i 47 ocenach bezruchu. Minimalne korelacje 0,986 i 0,821. To pomiar ze wskazanym wzorcem, niezależny od automatycznych etykiet.

**Kontrola dodatnia.** Do kopii 24 klatek każdej kamery dodano programowo teksturowany cel 54 × 48 px. Podano znane ramki. Tracker wykrył 12/12 przesunięć o 7 px oraz 11/11 odcinków bez ruchu na każdym tle. W kadrze nie było niezależnie poruszającego się fizycznego celu.

**HUD.** Osobna próba w Chromium z modułem XR i lokalnym API przetworzyła po 12 próbek z rzeczywistych kamer. Po jednej przejściowej odpowiedzi 503 przy starcie podglądu Loony uzyskano pełną serię. Oba źródła pokazały „Słabe światło”, a po zamrożeniu wejścia „Wynik wygasł”. Na Riderze liczba narysowanych ramek odpowiadała liczbie etykiet. Na Loonie nie pojawiła się żadna ramka. Nie testowano fizycznego wyświetlacza Questa.

- [ ] Powtórzyć przy lepszym oświetleniu z przedmiotem poruszającym się przed kamerami. Sprawdzić ruch, postój, odzyskanie ID i zgodność klasy.
- [ ] Po bezpiecznym zakończeniu rezerwacji Loony przeładować API. Przebudować aplikację Questa i sprawdzić HUD w goglach.

## 12N.1 — USB RGB i podczerwień

Vision odebrał z WinRT 11/11 wybranych par. W naturalnym kadrze zabrakło wspólnych punktów. Kalibracja na wygenerowanych parach przeszła poprawnie. Urządzenie nie udostępniło mapy głębi.

- [ ] Wydrukować przygotowany `test-results/usb-board.pdf` na matowym A4 w skali 100%. Sprawdzić linijką bok pola 22 mm i kontrast w IR. W razie braku PDF odtworzyć go według [instrukcji USB](usb-ir.md#optical-calibration).
- [ ] Po załadowaniu funkcji PowerShell z instrukcji uruchomić `Start-VenomUsbVision calibrate --out test-results/usb-rig.json`. Pokazać całą planszę 8 × 7 pól z marginesem w 10 różnych pozycjach w obu kamerach. Zmieniać kąt, odległość i położenie w kadrze.
- [ ] Zapisać rozbieżność czasową par (limit 35 ms) i błąd reprojekcji RMS (maks. 1 px). Sprawdzić wyrównanie przez `Start-VenomUsbVision live --remote --rig test-results/usb-rig.json`. Profil zostaje lokalnie. Wyrównanie obrazów samo w sobie nie daje odległości w metrach.

## 12O.2 — Meta Quest 3

Venom XR 1.1 przez Camera2 doszedł do pary 240. W pierwszych 12 parach było 8 pomiarów środka w zakresie 0,791–0,811 m i 4 bez wyniku. Para 240 dała 2,322 m. Log jest próbkowany. Odległości wzorcowych nie zmierzono.

- [ ] Powtórzyć [próbę w goglach](calibration.md#native-quest-3-capture) po zainstalowanej poprawce synchronizacji, dotąd sprawdzonej na JVM. Dobór preferuje pary do 5 ms, czeka do 150 ms na lepszą parę i dopuszcza do 15 ms wyłącznie dla podglądu RGB.
- [ ] W „Vision · kamery Questa” ustawić szczegółowy cel w środku kadru. Zmierzyć rzeczywistą odległość np. dla 0,5 m, 1 m i 2 m. Dla każdej pozycji zebrać pełną serię, zapisać `skew_ms`, `reason`, liczbę dopasowań i błąd pionowy (min. 12 dopasowań, maks. 1,5 px).
- [ ] Podać odsetek poprawnych pomiarów, przyczyny pominięć i medianę błędu bezwzględnego dla każdej odległości. Nie wyliczać odsetka dla całej sesji z wybranych wpisów logu.

## 12M.1 — Xiaomi C500 Pro

Na nieruchomej zasłonie kamera wykonała jedną korektę w lewo po dwóch potwierdzeniach celu. Przesunięcie wyniosło +91,19 i +1,30 px. Po STOP i powrocie zostało −0,01 i −0,02 px przy 640 × 360. Ruch celu sprawdzono dotąd programowo.

- [ ] W Pilocie otworzyć Smart Life → Xiaomi → podgląd → Vision. Wybrać [cel do śledzenia](motion.md) i przesuwać go w obie strony. Sprawdzić utrzymanie identyfikatora, centrowanie i stabilizację po korekcie.
- [ ] Zasłonić cel i wyprowadzić go z kadru. Sprawdzić zatrzymanie korekt, ręczne przejęcie i STOP. Zapisać liczbę korekt i błąd po ustabilizowaniu. Zakończyć śledzenie.

## 12Q — Smart Life

Zaufane wejście przyjęło 8/8 próbek Xiaomi. Każde z 7 źródeł udostępnia 17 sygnałów. W teście 6 próbek dało jedną decyzję po dwukrotnym wykryciu krzesła. Sceny nie uruchamiano. Nie pozostawiono aktywnych reguł Vision.

- [ ] Opcjonalnie, po wyborze konkretnej sceny, sprawdzić pojedyncze wykonanie i odporność na powtarzające się wykrycia. Po próbie przywrócić poprzedni stan reguł.

## Kamera Quest i natywna głębia

Oba natywne profile stereo i opcjonalny algorytm CUDA sprawdzono na Quest 3. W nieruchomym kadrze, po 45 klatek na profil, mediana opóźnienia całego strumienia wyniosła około 413 ms dla 640 oraz 1009 ms dla 1280. Pokrycie ważnych próbek stereo zależało od sceny; brak niezależnych odległości referencyjnych. Ciągłej pracy bez operatora po uśpieniu systemu nie zakwalifikowano.

Osobny skaner natywny dostarczył RGB, Environment Depth i pozę. Dostępne są niezależny podgląd głębi i zamrożone próbki referencyjne. Wyrównana głębia w siatce RGB wymaga jeszcze potwierdzenia kalibracji optycznej i synchronizacji. Zobacz [protokół pomiaru](providers.md#native-depth-measurement-and-spatial-projection).

- [ ] Sprawdzić głębię natywną dla co najmniej pięciu niezależnie zmierzonych odległości, z powtórzeniami, statystykami błędu i pokrycia.
- [ ] Potwierdzić transformację optyczną, intrinsics i synchronizację czasów z niepewnością przed kwalifikacją odległości w obrazie RGB.
- [ ] Niezależnie zakwalifikować pozę gogli i rejestrację mapy przed użyciem projekcji obiektów na wspólnej mapie 3D.
- [ ] Jeśli wymagana jest praca bez operatora, potwierdzić ciągłość akwizycji przy docelowej konfiguracji cyklu życia gogli.

Sprawdzono lokalną zgodę, zdalne zatrzymanie i wznowienie akwizycji oraz zamknięcie klienta Camera2 aplikacji. Śledzenie systemowe i zasilanie platformy działają niezależnie.
