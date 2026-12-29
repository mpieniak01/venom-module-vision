# Skanowanie przestrzeni w Venom Vision

## Sesja i źródła

Otwórz Vision i kartę map. Utwórz sesję, wybierz wyłącznie dostępne źródła i nadaj jej nazwę. Formularz pozwala wybrać rodzaj wkładu USB: geometrię (domyślnie) lub obserwację. Sesję obserwacji USB można również utworzyć przez POST /api/vision/v1/scans, np. z ciałem `{"session_id":"usb-observations","label":"Obserwacje","sources":["usb"],"contributions":{"usb":"observation"}}`. Geometria wymaga mapy, obserwacja wymaga manifestu dowodów.

- H40: wybierz odkurzacz z listy Smart Life i pobierz istniejącą mapę przestrzenną. Jeśli integracja jest niedostępna, można wybrać uprzednio zapisany plik MapDocument H40.
- Quest: w panelu XR uruchom skanowanie sceny WebXR na zgodnym headsetcie. Udziel wymaganych uprawnień, zakończ przechwytywanie i pobierz MapDocument. Zaimportuj go w sesji Vision albo połącz skaner z wybranym źródłem sesji za pomocą krótkotrwałego tokena. Bezpośredni transfer i weryfikacja sumy są opisane w [kontrakcie API](scan-sessions.md#direct-transfer-protocol-v1).
- USB RGB-IR: przygotuj obserwacje z zapisanych obrazów, bez wymogu metrycznej głębi i bez tworzenia mapy.
- USB RGB-D: pozyskaj zarejestrowane pomiary RGB i głębi oraz pozycję kolejnych nieruchomych stanowisk. Przygotuj plik NDJSON zgodnie z poniższą procedurą i wczytaj go do sesji.

Zakończenie sesji publikuje oddzielne mapy oczekujące na kwalifikację w katalogu oraz zachowuje manifesty obserwacji. Podgląd map umożliwia sprawdzenie geometrii i jednostek. Nie uaktywnia się mapy automatycznie po skanowaniu.

## Obserwacje RGB i IR

Dla zapisanych pakietów z istniejącego adaptera, z rzeczywistymi kanałami
obrazu, przygotuj manifest dowodów:

~~~bash
python -m venom_module_vision.scan_acquisition prepare-observations observations.json packet-1.json packet-2.json --clock-domain monotonic
~~~

Podaj rzeczywistą domenę zegara (`monotonic` lub `unix`). Narzędzie odczytuje
i sprawdza istniejące obrazy, zachowuje osobne czasy RGB i IR, identyfikator
sesji oraz SHA-256 oryginalnego pakietu. Zachowaj oryginały lokalnie i
prześlij manifest jako `format:evidence` dla źródła `observation` przez
[transfer porcjami](scan-sessions.md#direct-transfer-protocol-v1). Kwalifikacja
głębi i kalibracji wymaga niezależnych pomiarów. Obrazy mogą mieć różne
rozdzielczości.

## Kamera USB RGB-D

Na hoście mającym dostęp do kamery i obsługiwanego sterownika można użyć lokalnego narzędzia. Opcjonalny sterownik RealSense wymaga działającego pakietu Python pyrealsense2 i kamery zgodnej z użytymi profilami Z16/RGB8 640x480, 30 Hz. Moduł nie instaluje SDK ani nie podłącza urządzenia automatycznie.

~~~bash
python -m venom_module_vision.scan_acquisition capture-realsense station-a.json --session room-a --sequence 1
~~~

Polecenie rejestruje jedną parę obrazu i głębi, zachowuje zegar przechwycenia, dopasowuje kolor do układu optycznego głębi oraz przelicza jednostki sensora na milimetry. Odrzuca niezgodne domeny zegara i model głębi wymagający niedostępnej rektyfikacji. Można wskazać konkretne urządzenie przez --serial. W przypadku innego sensora wykorzystaj jego SDK lub istniejącą ścieżkę kalibracji, eksportując zarejestrowany Packet zgodny z [kontraktem adapterów](adapters.md).

Z każdej nieruchomej pozycji wykonaj pomiar, zapisz jej transformację optyczną do wspólnego układu pokoju oraz zweryfikuj kalibrację na niezależnym celu o zmierzonej odległości. Zachowaj raporty pomiarowe poza sesją jako dowód. Utwórz maskę PNG 8-bit w rozmiarze obrazu: 255 oznacza zweryfikowany obszar statyczny, 0 oznacza obszar dynamiczny, nieznany lub wykluczony. Zachowaj osobną maskę dla każdego pomiaru. Narzędzie wykluczy dodatkowo niedozwolone wartości głębi. Kamera RGB/IR bez pomiarów głębi wymaga innego źródła.

Manifest lokalny zawiera setup rekonstrukcji i listę stations. Przykład struktury dla jednego stanowiska (wartości intrinsics, position_m, orientation i flagi należy wypełnić na podstawie rzeczywistych pomiarów, a numery raportów odnotować w protokole):

~~~json
{
  "setup": {
    "frame_id": "room",
    "frame_revision": "survey-1",
    "voxel_m": 0.05
  },
  "stations": [
    {
      "packet": "station-a.json",
      "static_mask": "station-a-mask.png",
      "frame_revision": "survey-1",
      "pose": {
        "frame": "room",
        "orientation": null,
        "position_m": null
      },
      "calibration": {
        "calibration_id": "calibration-1",
        "source_id": "rgbd",
        "width": 640,
        "height": 480,
        "calibration": {"intrinsics": null, "depth_aligned": true},
        "invalid_depth_mm": [65535]
      },
      "pose_report": "survey-a",
      "calibration_report": "calibration-report",
      "pose_verified": false,
      "calibration_verified": false,
      "static_mask_reviewed": false
    }
  ]
}
~~~

Po odnotowaniu pozy 6DoF, identycznych parametrów kalibracji w pakiecie i raporcie oraz niezależnej kontroli zmień flagi zgodnie z wynikami. Powtórz element stations dla kolejnych punktów widzenia. Następnie:

~~~bash
python -m venom_module_vision.scan_acquisition prepare manifest.json room-scan.ndjson
~~~

Zachowaj manifest, oryginalne pakiety, maski i raporty wraz z sumą SHA-256 manifestu i przygotowanego NDJSON w protokole odbioru. Wybierz room-scan.ndjson w sesji Vision. Rekonstrukcja nadal jest mapą oczekującą na kwalifikację. Mapa nie potwierdza pokrycia całego pomieszczenia na podstawie samej liczby punktów. Przeglądaj obszary zasłonięte i wykonaj dodatkowe pomiary, jeśli potrzebne.

## Rejestracja i odbiór

Dopasowanie wykonaj na mapach zapisanych w katalogu. Wskaż zweryfikowany cel metryczny oraz co najmniej cztery niezależne punkty FIT i trzy osobne punkty CHECK, zgodnie z [kontraktem rejestracji](spatial-registration.md). Zapisz wyniki błędów i transformacji; dopasowanie H40 w komórkach ma charakter diagnostyczny. Odbiór fizyczny obejmuje niezależną kontrolę wymiarów, orientacji, powtarzalność pomiaru, pokrycie i stabilność układu odniesienia.
