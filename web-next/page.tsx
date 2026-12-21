"use client";

import { apiFetch } from "@/lib/api-client";
import { useLanguage } from "@/lib/i18n";
import { createBrowserUuid } from "@/lib/optional-modules/transport";
import VisionPanel from "./panel";

export default function VisionPage() {
  const { language } = useLanguage();
  return (
    <VisionPanel
      language={language}
      request={apiFetch}
      uuid={createBrowserUuid}
    />
  );
}
