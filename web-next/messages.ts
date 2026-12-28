export type Language = "pl" | "en" | "de";

const messages = {
  live: ["Na żywo", "Live", "Live"],
  defaultMode: [
    "Domyślny tryb obrazu na żywo",
    "Default live view",
    "Standard für Livebilder",
  ],
  mode: ["Obraz i analiza", "Video and analysis", "Bild und Analyse"],
  raw: ["Surowy · bez analizy", "Raw · no analysis", "Rohbild · ohne Analyse"],
  sourceMode: [
    "Analiza · według źródła",
    "Analysis · source settings",
    "Analyse · laut Quelle",
  ],
  inherit: ["Domyślnie", "Default", "Standard"],
  saveFailure: [
    "Nie udało się zapisać ustawienia obrazu.",
    "Could not save the video setting.",
    "Bildeinstellung konnte nicht gespeichert werden.",
  ],
  library: [
    "Symulacja i pliki",
    "Simulation and files",
    "Simulation und Dateien",
  ],
  liveHint: [
    "Odśwież kamery, aby zebrać dostępne podglądy w jednym miejscu. Prywatne źródła dodasz w ustawieniach kamer.",
    "Refresh cameras to collect available previews in one place. Add private sources in camera settings.",
    "Kameras aktualisieren, um verfügbare Vorschauen zu sammeln. Private Quellen in den Kameraeinstellungen hinzufügen.",
  ],
  wifiStart: ["Otwórz podgląd Xiaomi", "Open Xiaomi preview", "Xiaomi-Vorschau öffnen"],
  wifiStop: [
    "Zatrzymaj Xiaomi w Vision",
    "Stop Xiaomi in Vision",
    "Xiaomi in Vision stoppen",
  ],
  wifiFailed: [
    "Brak obrazu z Xiaomi. Sprawdź kamerę i konfigurację Smart Life.",
    "No Xiaomi video. Check camera and Smart Life settings.",
    "Kein Xiaomi-Bild. Kamera und Smart Life prüfen.",
  ],
  wifiMultiple: [
    "Kilka kamer Wi-Fi. Wybierz źródło w Smart Life.",
    "Multiple Wi-Fi cameras. Select one in Smart Life.",
    "Mehrere WLAN-Kameras. Quelle in Smart Life wählen.",
  ],
  wifiStale: [
    "Brak nowych klatek z analizy",
    "No fresh analysis frames",
    "Keine aktuellen Analysebilder",
  ],
  wall: ["Kamery", "Cameras", "Kameras"],
  active: ["Aktywne podglądy", "Active feeds", "Aktive Bilder"],
  idle: ["Brak danych w Vision", "No data in Vision", "Keine Daten in Vision"],
  recent: [
    "Klatki w Vision · ostatnie 15 s",
    "Frames in Vision · last 15 s",
    "Bilder in Vision · letzte 15 s",
  ],
  refresh: ["Odśwież kamery", "Refresh cameras", "Kameras aktualisieren"],
  cameraSettings: ["Ustawienia kamer i połączenia prywatne", "Camera settings and private connections", "Kameraeinstellungen und private Verbindungen"],
  sourceUnavailable: ["Źródło niedostępne", "Source unavailable", "Quelle nicht verfügbar"],
  noSignal: ["Brak obrazu z kamery", "No camera image", "Kein Kamerabild"],
  received: [
    "Vision odbiera obraz",
    "Vision receives frames",
    "Vision empfängt Bilder",
  ],
  hidden: [
    "Podgląd nieudostępniony w tej karcie",
    "Preview not shared in this tab",
    "Vorschau in diesem Tab nicht freigegeben",
  ],
  passive: [
    "Xiaomi, Rider-Pi i Loona są sprawdzane automatycznie. Dodane połączenia prywatne są odświeżane razem z nimi.",
    "Xiaomi, Rider-Pi and Loona are checked automatically. Added private connections are refreshed together with them.",
    "Xiaomi, Rider-Pi und Loona werden automatisch geprüft. Private Verbindungen werden gemeinsam aktualisiert.",
  ],
  open: ["Otwórz panel", "Open panel", "Panel öffnen"],
  provider: [
    "Kod z dostawcy USB lub RTSP",
    "USB or RTSP provider key",
    "Code vom USB- oder RTSP-Anbieter",
  ],
  headset: [
    "W goglach wybierz „Udostępnij w Vision”",
    "Select “Share with Vision” in the headset",
    "Im Headset „In Vision teilen“ wählen",
  ],
  paired: ["Połączenie", "Connection", "Verbindung"],
  invalidKey: [
    "Wpisz 32 znaki kodu (0–9, a–f).",
    "Enter 32 characters (0–9, a–f).",
    "32 Zeichen eingeben (0–9, a–f).",
  ],
  duplicate: [
    "Ten kod już dodano.",
    "Already connected.",
    "Code bereits hinzugefügt.",
  ],
  onlyLive: ["Tylko aktywne", "Active only", "Nur aktive"],
  enlarge: ["Powiększ", "Expand", "Vergrößern"],
  restore: ["Wszystkie kamery", "All cameras", "Alle Kameras"],
  pan: ["Obrót", "Pan", "Schwenken"],
  tilt: ["Pochylenie", "Tilt", "Neigen"],
  pose: ["Pozycja", "Pose", "Pose"],
  metric_depth: ["Głębia w metrach", "Metric depth", "Tiefe in Metern"],
  frame_identity: ["ID klatki", "Frame ID", "Bild-ID"],
  tracking: ["Śledzenie ID", "ID tracking", "ID-Verfolgung"],
  recognition: ["Rozpoznawanie", "Recognition", "Erkennung"],
  waiting: [
    "Oczekiwanie na obraz z panelu",
    "Waiting for panel video",
    "Warten auf das Kamerabild",
  ],
  connect: ["Połącz", "Connect", "Verbinden"],
  disconnect: ["Rozłącz", "Disconnect", "Trennen"],
  key: [
    "Kod z Questa, USB lub RTSP",
    "Quest, USB or RTSP view key",
    "Quest-, USB- oder RTSP-Code",
  ],
  noView: [
    "Kod jest nieaktywny lub dostawca przestał przesyłać obraz.",
    "The view key is inactive or the provider stopped sending frames.",
    "Der Code ist inaktiv oder die Übertragung wurde beendet.",
  ],
  panels: ["Panele sterowania", "Control panels", "Bedienfelder"],
  automatic: [
    "Dostępne dla reguł Smart Life",
    "Available to Smart Life rules",
    "Für Smart Life Regeln verfügbar",
  ],
  private: [
    "Automatyka wyłączona",
    "Automation disabled",
    "Automatisierung deaktiviert",
  ],
  inference: ["Analiza modelu", "Inference", "Inferenz"],
  skew: ["Rozbieżność strumieni", "Stream skew", "Zeitversatz"],
  offline: ["Tryb offline", "Offline mode", "Offline-Modus"],
  info: [
    "Dane testowe i pliki lokalne. Kamery pozostają wyłączone.",
    "Test data and local files. Cameras stay off.",
    "Testdaten und lokale Dateien. Die Kameras bleiben aus.",
  ],
  sources: ["Źródła obrazu", "Image sources", "Bildquellen"],
  compare: [
    "Porównaj do 4 źródeł",
    "Compare up to 4 sources",
    "Bis zu 4 Quellen vergleichen",
  ],
  loading: ["Trwa analiza…", "Analyzing…", "Analyse läuft…"],
  unavailable: [
    "Brak połączenia z modułem Vision.",
    "Vision is unavailable.",
    "Vision nicht erreichbar.",
  ],
  failed: [
    "Nie udało się przeanalizować klatki.",
    "Frame analysis failed.",
    "Bildanalyse fehlgeschlagen.",
  ],
  invalid: [
    "Nie można odczytać tego pliku. Użyj JPG, PNG, MP4 lub WebM.",
    "Cannot read this file. Use JPG, PNG, MP4 or WebM.",
    "Datei nicht lesbar. JPG, PNG, MP4 oder WebM verwenden.",
  ],
  retry: ["Ponów", "Retry", "Wiederholen"],
  replay: ["Od początku", "Restart", "Neustart"],
  model: ["Profil analizy", "Analysis profile", "Analyseprofil"],
  missing: ["niedostępny", "unavailable", "nicht verfügbar"],
  demoHint: [
    "Demo RGB wykrywa tylko kolorowe pola. Do zdjęć i filmów wybierz SegFormer lub HOG.",
    "Demo RGB detects colored patches only. Choose SegFormer or HOG for images and video.",
    "Demo RGB erkennt nur Farbflächen. Für Bilder und Videos SegFormer oder HOG wählen.",
  ],
  demo: ["Symulacja", "Simulation", "Simulation"],
  upload: ["Otwórz plik", "Open file", "Datei öffnen"],
  clear: ["Zamknij plik", "Close file", "Datei schließen"],
  files: [
    "Wybrane klatki trafią do API Venoma.",
    "Selected frames go to Venom’s API.",
    "Ausgewählte Bilder werden an die Venom-API gesendet.",
  ],
  pause: ["Pauza", "Pause", "Pause"],
  play: ["Odtwórz", "Play", "Abspielen"],
  next: ["Następna klatka", "Next frame", "Nächstes Bild"],
  end: ["Koniec nagrania", "End of recording", "Ende der Aufnahme"],
  layers: ["Warstwy", "Layers", "Ebenen"],
  segmentation: ["Segmentacja", "Segmentation", "Segmentierung"],
  depth: ["Głębia", "Depth", "Tiefe"],
  sensor: ["Czujnik", "Sensor", "Sensor"],
  estimated: ["AI · względna", "AI · relative", "KI · relativ"],
  right: ["Prawe oko", "Right eye", "Rechtes Auge"],
  boxes: ["Ramki", "Boxes", "Rahmen"],
  objects: ["Obiekty", "Objects", "Objekte"],
  settings: ["Ustawienia", "Settings", "Einstellungen"],
  chooseDetails: ["Wybierz obiekty lub ustawienia na kaflu kamery.", "Select objects or settings on a camera card.", "Objekte oder Einstellungen auf einer Kamerakarte auswählen."],
  noAnalysis: ["Brak bieżącej analizy", "No current analysis", "Keine aktuelle Analyse"],
  liveList: ["Lista na żywo", "Live list", "Live-Liste"],
  frozenList: ["Lista wstrzymana", "List paused", "Liste pausiert"],
  freezeList: ["Wstrzymaj listę", "Pause list", "Liste pausieren"],
  resumeList: ["Wznów listę", "Resume list", "Liste fortsetzen"],
  previousPage: ["Poprzednia", "Previous", "Zurück"],
  nextPage: ["Następna", "Next", "Weiter"],
  page: ["Strona", "Page", "Seite"],
  none: [
    "Brak wykrytych obiektów",
    "No objects detected",
    "Keine Objekte erkannt",
  ],
  quality: ["Obraz", "Image", "Bild"],
  ok: ["prawidłowy", "normal", "normal"],
  low_light: ["słabe światło", "low light", "wenig Licht"],
  low_contrast: ["niski kontrast", "low contrast", "geringer Kontrast"],
  too_dark: ["za ciemno", "too dark", "zu dunkel"],
  overexposed: ["prześwietlenie", "overexposed", "überbelichtet"],
  enhanced: [
    "korekcja jasności",
    "brightness corrected",
    "Helligkeit korrigiert",
  ],
  rejected: [
    "Odrzucone detekcje",
    "Rejected detections",
    "Verworfene Erkennungen",
  ],
  noEvidence: [
    "Nie można ocenić obecności obiektów",
    "Cannot assess object presence",
    "Objekte nicht beurteilbar",
  ],
  camera: ["Ruch kamery", "Camera motion", "Kamerabewegung"],
  diagnostics: ["Diagnostyka", "Diagnostics", "Diagnose"],
  streams: ["Strumienie", "Streams", "Streams"],
  features: ["Możliwości", "Capabilities", "Funktionen"],
  new: ["nowy", "new", "neu"],
  moving: ["ruch", "moving", "bewegt"],
  static: ["bez ruchu", "static", "statisch"],
  unknown: ["nieustalony", "unknown", "unbekannt"],
  stable: ["stabilna", "stable", "stabil"],
  initial: ["start", "initial", "Start"],
  lost: ["utrata śledzenia", "tracking lost", "Spur verloren"],
} as const;

export type Translate = (key: keyof typeof messages) => string;

export function translate(language: Language): Translate {
  const index = { pl: 0, en: 1, de: 2 }[language];
  return (key) => messages[key][index];
}

export function motionLabel(t: Translate, state: string) {
  switch (state) {
    case "new":
    case "moving":
    case "static":
    case "unknown":
    case "stable":
    case "initial":
    case "lost":
      return t(state);
    default:
      return state;
  }
}
