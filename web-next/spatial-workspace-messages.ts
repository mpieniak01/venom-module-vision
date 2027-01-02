import type { Language } from "./messages";

const labels = {
  model: ["Model pomieszczenia", "Room model", "Raummodell"],
  shared: ["Wspólny model", "Shared model", "Gemeinsames Modell"],
  sourceLocal: ["Układ źródłowy", "Source coordinate system", "Quellkoordinatensystem"],
  sourceCatalogue: ["Katalog rewizji", "Revision catalogue", "Revisionskatalog"],
  sources: ["Źródła pomieszczenia", "Room sources", "Raumquellen"],
  selectRevision: ["Wybierz model lub rewizję", "Choose model or revision", "Modell oder Revision wählen"],
  openMap: ["Otwórz mapę", "Open map", "Karte öffnen"],
  sourceWarning: ["Podgląd we własnych współrzędnych źródła. Rejestracja i skala mogą wymagać pomiaru.", "Preview in the source coordinate system. Registration and scale may require measurement.", "Vorschau in Quellkoordinaten. Registrierung und Maßstab können Messungen erfordern."],
  qualified: ["Zakwalifikowany", "Qualified", "Qualifiziert"],
  estimated: ["Gotowy do planowania", "Ready for planning", "Bereit zur Planung"],
  estimatedFree: ["Przejezdne wg modelu", "Traversable according to model", "Laut Modell befahrbar"],
  estimatedOccupancy: ["Przejezdność z geometrii Quest, H40 i zdjęć", "Traversability from Quest geometry, H40 and photos", "Befahrbarkeit aus Quest-Geometrie, H40 und Fotos"],
  partial: ["Częściowy", "Partial", "Teilweise"],
  pending: ["Oczekuje na kwalifikację", "Awaiting qualification", "Qualifizierung ausstehend"],
  conflict: ["Konflikt", "Conflict", "Konflikt"],
  unavailable: ["Niedostępny", "Unavailable", "Nicht verfügbar"],
  reference: ["Mapa odniesienia", "Reference map", "Referenzkarte"],
  registered: ["Zarejestrowano", "Registered", "Registriert"],
  invalid: ["Nieprawidłowy", "Invalid", "Ungültig"],
  unregistered: ["Brak rejestracji", "Unregistered", "Nicht registriert"],
  preferred: ["Preferowana", "Preferred", "Bevorzugt"],
  geometry: ["Geometria skanu", "Scan geometry", "Scangeometrie"],
  occupancy: ["Zajętość wspólna (2D)", "Shared occupancy (2D)", "Gemeinsame Belegung (2D)"],
  occupancyMissing: ["Brak zakwalifikowanej siatki zajętości dla tej rewizji pomieszczenia.", "No qualified occupancy grid for this room revision.", "Kein qualifiziertes Belegungsraster für diese Raumrevision."],
  shared3D: ["Wspólna geometria 3D wymaga kwalifikacji transformacji przestrzennych.", "Shared 3D geometry requires qualification of spatial transforms.", "Gemeinsame 3D-Geometrie erfordert qualifizierte räumliche Transformationen."],
  provenance: ["Pochodzenie warstw", "Layer provenance", "Ebenenherkunft"],
  cellHelp: ["Kliknij pole siatki lub użyj strzałek, aby sprawdzić jego dowody.", "Click a grid cell or use the arrow keys to inspect its evidence.", "Klicken Sie auf eine Rasterzelle oder verwenden Sie die Pfeiltasten, um ihre Nachweise zu prüfen."],
  included: ["Uwzględniono", "Included", "Einbezogen"],
  excluded: ["Pominięto", "Excluded", "Ausgeschlossen"],
  no_evidence: ["Brak dowodu", "No evidence", "Kein Nachweis"],
  calibration: ["Kalibracja kamer", "Camera calibration", "Kamerakalibrierung"],
  calibrationCurrent: ["Bieżąca kalibracja kamer", "Current camera calibration", "Aktuelle Kamerakalibrierung"],
  calibrationHistory: ["Historia i pozostałe profile kalibracji", "Calibration history and other profiles", "Kalibrierungsverlauf und weitere Profile"],
  scoped: ["Przypisana do pokoju", "Assigned to room", "Raum zugeordnet"],
  unverified: ["Przypisanie niezweryfikowane", "Assignment unverified", "Zuordnung ungeprüft"],
  areaUnassigned: ["Obszar bez powiązania", "Area not assigned", "Bereich nicht zugeordnet"],
  referenceAlignment: ["Dopasowanie referencyjne", "Reference alignment", "Referenzausrichtung"],
  referenceRobot: ["Rider-Pi · ostatnio potwierdzone G · pozycja bieżąca niezweryfikowana", "Rider-Pi · last confirmed G · current pose unverified", "Rider-Pi · zuletzt bestätigtes G · aktuelle Position ungeprüft"],
  sourceGeometry: ["Geometria źródłowa", "Source geometry", "Quellgeometrie"],
  robotPose: ["Pozycja robota", "Robot pose", "Roboterposition"],
  objects: ["Obiekty pomieszczenia", "Room objects", "Raumobjekte"],
  objectProjection: ["Położenia katalogowe wymagają kwalifikacji do wspólnego układu.", "Catalogue placements require qualification in the shared frame.", "Katalogpositionen benötigen eine Qualifizierung im gemeinsamen Koordinatensystem."],
  emptyRoom: ["Brak map przypisanych do tego pomieszczenia. Wybierz rewizję z katalogu, aby dodać przypisanie.", "No maps assigned to this room. Choose a revision from the catalogue to assign it.", "Keine Karten diesem Raum zugewiesen. Wählen Sie eine Revision aus dem Katalog."] ,
  robot_pose_unknown: ["Nie potwierdzono pozycji robotów.", "Robot poses have not been verified.", "Roboterpositionen sind noch nicht bestätigt."],
  shared_space_missing: ["Brak zakwalifikowanego wspólnego układu współrzędnych.", "No qualified shared coordinate frame.", "Kein qualifiziertes gemeinsames Koordinatensystem."],
  shared_space_conflict: ["Wykryto kilka konkurencyjnych wspólnych modeli. Wybierz właściwy model.", "Several competing shared models were found. Choose the correct model.", "Mehrere konkurrierende gemeinsame Modelle gefunden. Wählen Sie das passende Modell."],
  room_geometry_unqualified: ["Geometria pomieszczenia wymaga weryfikacji pomiarów.", "Room geometry requires measurement verification.", "Die Raumgeometrie erfordert eine Überprüfung der Messungen."],
  qualified_occupancy_missing: ["Brak zweryfikowanej siatki wolnych i zajętych pól.", "No verified grid of free and occupied cells.", "Kein verifiziertes Raster freier und belegter Zellen."],
  source_occupancy_disagreement: ["Źródła wskazują różną zajętość tych samych pól.", "Sources disagree about occupancy of the same cells.", "Die Quellen melden unterschiedliche Belegungen derselben Zellen."],
  qualified_geometry: ["Zweryfikowana geometria źródła.", "Verified source geometry.", "Verifizierte Quellgeometrie."],
  supported_occupancy_missing: ["Źródło nie dostarcza danych zajętości odpowiednich do połączenia.", "The source provides no supported occupancy evidence for fusion.", "Die Quelle liefert keine geeigneten Belegungsdaten zur Zusammenführung."],
  source_registration_unqualified: ["Powiązanie źródła ze wspólnym modelem wymaga weryfikacji.", "Source registration with the shared model requires verification.", "Die Registrierung der Quelle im gemeinsamen Modell muss überprüft werden."],
  unknownReason: ["Nieznana przyczyna. Sprawdź szczegóły techniczne.", "Unknown reason. Check the technical details.", "Unbekannter Grund. Prüfen Sie die technischen Details."],
} as const;

export type SpatialLabel = keyof typeof labels;
export function spatialText(lang: Language, key: SpatialLabel): string {
  return labels[key][lang === "pl" ? 0 : lang === "en" ? 1 : 2];
}

export function spatialReason(lang: Language, reason: string): string {
  return spatialText(lang, Object.hasOwn(labels, reason) ? reason as SpatialLabel : "unknownReason");
}
