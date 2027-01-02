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
  scoped: ["Przypisana do pokoju", "Assigned to room", "Raum zugeordnet"],
  unverified: ["Przypisanie niezweryfikowane", "Assignment unverified", "Zuordnung ungeprüft"],
  areaUnassigned: ["Obszar bez powiązania", "Area not assigned", "Bereich nicht zugeordnet"],
  robotPose: ["Pozycja robota", "Robot pose", "Roboterposition"],
  objects: ["Obiekty pomieszczenia", "Room objects", "Raumobjekte"],
  objectProjection: ["Położenia katalogowe wymagają kwalifikacji do wspólnego układu.", "Catalogue placements require qualification in the shared frame.", "Katalogpositionen benötigen eine Qualifizierung im gemeinsamen Koordinatensystem."],
  emptyRoom: ["Brak map przypisanych do tego pomieszczenia. Wybierz rewizję z katalogu, aby dodać przypisanie.", "No maps assigned to this room. Choose a revision from the catalogue to assign it.", "Keine Karten diesem Raum zugewiesen. Wählen Sie eine Revision aus dem Katalog."] ,
} as const;

export type SpatialLabel = keyof typeof labels;
export function spatialText(lang: Language, key: SpatialLabel): string {
  return labels[key][lang === "pl" ? 0 : lang === "en" ? 1 : 2];
}
