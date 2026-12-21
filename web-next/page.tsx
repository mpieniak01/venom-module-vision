"use client";

import { apiFetch } from "@/lib/api-client";
import { useLanguage } from "@/lib/i18n";
import { createBrowserUuid } from "@/lib/optional-modules/transport";
import { startVisionStream } from "@/lib/optional-modules/vision-stream";
import VisionPanel from "./panel";
import { VisionMode } from "@/lib/optional-modules/vision-mode";

export default function VisionPage() {
  const { language } = useLanguage();
  return (
    <VisionPanel
      language={language}
      request={apiFetch}
      startCamera={startVisionStream}
      riderMode={(owner,refresh)=><VisionMode source="rider" language={language} owner={owner} onChange={refresh}/>}
      uuid={createBrowserUuid}
    />
  );
}
