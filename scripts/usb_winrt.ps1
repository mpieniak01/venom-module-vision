# Windows PowerShell 5.1. Only write the binary protocol to stdout.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Capture.Frames.MediaFrameSourceGroup,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCapture,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCaptureInitializationSettings,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.Frames.MediaFrameReader,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.Frames.MediaFrameReaderStartStatus,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.Frames.MediaFrameSource,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.Buffer,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics,ContentType=WindowsRuntime]

function Get-VisionTask($name) {
    [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq $name
    } | Select-Object -First 1
}
$operation = Get-VisionTask 'IAsyncOperation`1'
$action = Get-VisionTask 'IAsyncAction'
function Wait-VisionAction($op) {
    $action.Invoke($null, @($op)).GetAwaiter().GetResult() | Out-Null
}
function Get-VisionValue($op, [Type]$type) {
    $operation.MakeGenericMethod($type).Invoke($null, @($op)).GetAwaiter().GetResult()
}
function Write-VisionFrame($fr) {
    $bm = $fr.VideoMediaFrame.SoftwareBitmap
    $w = $bm.PixelWidth
    $h = $bm.PixelHeight
    if ("$($bm.BitmapPixelFormat)" -notin @('Nv12','Gray8') -or $w * $h -gt 8294400) {
        throw 'Unsupported camera format'
    }
    $buf = [Windows.Storage.Streams.Buffer]::new([uint32]($w * $h * 2))
    $bm.CopyToBuffer($buf)
    $bytes = [System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::ToArray($buf)
    $out.Write([int]$w)
    $out.Write([int]$h)
    $out.Write([double]$fr.SystemRelativeTime.TotalMilliseconds)
    $out.Write([int]$bytes.Length)
    $out.Write([byte[]]$bytes)
}
function Write-VisionPair {
    for ($n=0; $n -lt 100; $n++) {
        $frames = @()
        try {
            Start-Sleep -Milliseconds 35
            foreach ($reader in $readers) {
                $fr = $reader.TryAcquireLatestFrame()
                if ($fr) { $frames += $fr }
            }
            if ($frames.Count -ne 2) { continue }
            $a = $frames[0].SystemRelativeTime
            $b = $frames[1].SystemRelativeTime
            if ($null -eq $a -or $null -eq $b -or [math]::Abs($a.TotalMilliseconds-$b.TotalMilliseconds) -gt 35) { continue }
            foreach ($fr in $frames) { Write-VisionFrame $fr }
            $out.Flush()
            return
        } finally {
            foreach ($fr in $frames) { $fr.Dispose() }
        }
    }
    throw 'No synchronized pair within 35 ms'
}
$groups = Get-VisionValue ([Windows.Media.Capture.Frames.MediaFrameSourceGroup]::FindAllAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Media.Capture.Frames.MediaFrameSourceGroup]])
$devices = @($groups | Where-Object {
    $_.SourceInfos[0].Id -match 'vid_0c45&pid_6375&' -and "$($_.SourceInfos[0].SourceKind)" -in @('Color','Infrared')
} | Sort-Object { "$($_.SourceInfos[0].SourceKind)" })
if ($devices.Count -ne 2 -or $devices[0].SourceInfos[0].SourceKind -eq $devices[1].SourceInfos[0].SourceKind) {
    throw 'Expected one USB RGB/IR pair'
}
$inputPipe = [Console]::OpenStandardInput()
$out = [System.IO.BinaryWriter]::new([Console]::OpenStandardOutput())
$caps = @()
$readers = @()
try {
    foreach ($device in $devices) {
        $init = New-Object Windows.Media.Capture.MediaCaptureInitializationSettings
        $init.SourceGroup = $device
        $init.StreamingCaptureMode = 'Video'
        $init.MemoryPreference = 'Cpu'
        $init.SharingMode = 'SharedReadOnly'
        $cap = New-Object Windows.Media.Capture.MediaCapture
        $caps += $cap
        Wait-VisionAction ($cap.InitializeAsync($init))
        $source = ($cap.FrameSources | Select-Object -First 1).Value
        if ($source.CurrentFormat.Subtype -notin @('NV12','L8')) { throw 'Unsupported format' }
        $reader = Get-VisionValue ($cap.CreateFrameReaderAsync($source)) ([Windows.Media.Capture.Frames.MediaFrameReader])
        $readers += $reader
        $status = Get-VisionValue ($reader.StartAsync()) ([Windows.Media.Capture.Frames.MediaFrameReaderStartStatus])
        if ("$status" -ne 'Success') { throw 'Reader error' }
    }
    Start-Sleep -Milliseconds 800
    $identity = ($devices | ForEach-Object { $_.SourceInfos[0].Id }) -join '|'
    $hash = [System.Security.Cryptography.SHA256]::Create()
    $out.Write([byte[]]$hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($identity)))
    $out.Flush()
    while ($inputPipe.ReadByte() -eq 1) { Write-VisionPair }
} finally {
    foreach ($r in $readers) {
        try { Wait-VisionAction ($r.StopAsync()) } finally { $r.Dispose() }
    }
    foreach ($cap in $caps) { $cap.Dispose() }
}
