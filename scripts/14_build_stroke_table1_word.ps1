$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$csvPath = Join-Path $root "output\tables\stroke_table1_by_rimb_quartile.csv"
$outPath = Join-Path $root "output\stroke_table1_final.docx"
$tmpRoot = Join-Path $root "output\tmp_table1_docx"

if (Test-Path $tmpRoot) {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force
}

New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $tmpRoot "_rels") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $tmpRoot "word") | Out-Null

$rows = Import-Csv $csvPath

function Escape-Xml([string]$text) {
    if ($null -eq $text) { return "" }
    return [System.Security.SecurityElement]::Escape($text)
}

function Format-VarName([string]$raw) {
    $map = @{
        "N" = "N"
        "age" = "Age, years"
        "sbp" = "Systolic blood pressure, mmHg"
        "stroke_final" = "Incident stroke during follow-up"
        "female=0.0" = "Male"
        "female=1.0" = "Female"
        "edu_level=0.0" = "Low education"
        "edu_level=1.0" = "Middle education"
        "edu_level=2.0" = "High education"
        "partnered=0.0" = "Not partnered"
        "partnered=1.0" = "Partnered"
        "smoke3=0.0" = "Never smoker"
        "smoke3=1.0" = "Former smoker"
        "smoke3=2.0" = "Current smoker"
        "drink_current=0.0" = "Not current drinker"
        "drink_current=1.0" = "Current drinker"
        "htn=0.0" = "No hypertension"
        "htn=1.0" = "Hypertension"
        "diabetes=0.0" = "No diabetes"
        "diabetes=1.0" = "Diabetes"
        "heart_dz=0.0" = "No heart disease"
        "heart_dz=1.0" = "Heart disease"
    }
    if ($map.ContainsKey($raw)) { return $map[$raw] }
    return $raw
}

function New-Paragraph([string]$text, [string]$just = "left", [switch]$bold, [switch]$italic, [int]$size = 21) {
    $jc = switch ($just) {
        "center" { '<w:jc w:val="center"/>' }
        default { '<w:jc w:val="left"/>' }
    }
    $rPr = "<w:rPr>"
    if ($bold) { $rPr += "<w:b/>" }
    if ($italic) { $rPr += "<w:i/>" }
    $rPr += "<w:sz w:val=""$size""/><w:szCs w:val=""$size""/></w:rPr>"
    return "<w:p><w:pPr>$jc</w:pPr><w:r>$rPr<w:t xml:space=""preserve"">$(Escape-Xml $text)</w:t></w:r></w:p>"
}

function New-TableCell([string]$text, [int]$width, [switch]$bold, [string]$align = "center") {
    $jc = if ($align -eq "left") { "left" } else { "center" }
    $rPr = "<w:rPr>"
    if ($bold) { $rPr += "<w:b/>" }
    $rPr += "<w:sz w:val=""19""/><w:szCs w:val=""19""/></w:rPr>"
    return "<w:tc><w:tcPr><w:tcW w:w=""$width"" w:type=""dxa""/></w:tcPr><w:p><w:pPr><w:jc w:val=""$jc""/></w:pPr><w:r>$rPr<w:t xml:space=""preserve"">$(Escape-Xml $text)</w:t></w:r></w:p></w:tc>"
}

function New-TableRow([string[]]$values, [switch]$header) {
    $widths = @(4200, 1500, 1500, 1500, 1500)
    $cells = for ($i = 0; $i -lt $values.Count; $i++) {
        $align = if ($i -eq 0) { "left" } else { "center" }
        New-TableCell -text $values[$i] -width $widths[$i] -bold:$header -align $align
    }
    return "<w:tr>$($cells -join '')</w:tr>"
}

function New-CohortTable([object[]]$allRows, [string]$cohort) {
    $sub = $allRows | Where-Object { $_.cohort -eq $cohort }
    $orderedVars = $sub | Select-Object -ExpandProperty variable -Unique
    $tableRows = @()
    $tableRows += New-TableRow -values @("Characteristic", "Q1", "Q2", "Q3", "Q4") -header
    foreach ($var in $orderedVars) {
        $vals = @()
        $vals += (Format-VarName $var)
        foreach ($q in @("Q1", "Q2", "Q3", "Q4")) {
            $match = $sub | Where-Object { $_.variable -eq $var -and $_.quartile -eq $q } | Select-Object -First 1
            $vals += if ($null -ne $match) { [string]$match.stat } else { "" }
        }
        $tableRows += New-TableRow -values $vals
    }
    return @"
<w:tbl>
  <w:tblPr>
    <w:tblW w:w="10200" w:type="dxa"/>
    <w:tblBorders>
      <w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>
      <w:left w:val="single" w:sz="8" w:space="0" w:color="auto"/>
      <w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/>
      <w:right w:val="single" w:sz="8" w:space="0" w:color="auto"/>
      <w:insideH w:val="single" w:sz="6" w:space="0" w:color="auto"/>
      <w:insideV w:val="single" w:sz="6" w:space="0" w:color="auto"/>
    </w:tblBorders>
  </w:tblPr>
  <w:tblGrid>
    <w:gridCol w:w="4200"/>
    <w:gridCol w:w="1500"/>
    <w:gridCol w:w="1500"/>
    <w:gridCol w:w="1500"/>
    <w:gridCol w:w="1500"/>
  </w:tblGrid>
  $($tableRows -join "`n")
</w:tbl>
"@
}

$body = @()
$body += New-Paragraph -text "Table 1. Baseline Characteristics by Cumulative RIMB Quartile" -just center -bold -size 28
$body += New-Paragraph -text "Final version based on the Wave 10 ELSA analytic freeze after SBP cleaning." -just center -italic -size 21
$body += New-Paragraph -text ""
$body += New-Paragraph -text "CHARLS" -bold -size 24
$body += New-CohortTable -allRows $rows -cohort "CHARLS"
$body += New-Paragraph -text ""
$body += New-Paragraph -text "ELSA" -bold -size 24
$body += New-CohortTable -allRows $rows -cohort "ELSA"
$body += New-Paragraph -text ""
$body += New-Paragraph -text "Values are mean (SD) for continuous variables and n (%) for categorical variables, except incident stroke during follow-up, which is shown as proportion (SD). SBP values were cleaned before tabulation by treating values below 70 mmHg or above 250 mmHg as invalid or missing." -italic -size 18

$contentTypes = @"
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"@

$rels = @"
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"@

$document = @"
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
 xmlns:v="urn:schemas-microsoft-com:vml"
 xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:w10="urn:schemas-microsoft-com:office:word"
 xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"
 xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"
 xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk"
 xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
 mc:Ignorable="w14 wp14">
  <w:body>
    $($body -join "`n")
    <w:sectPr>
      <w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/>
      <w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720" w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"@

Set-Content -LiteralPath (Join-Path $tmpRoot "[Content_Types].xml") -Value $contentTypes -Encoding UTF8
Set-Content -LiteralPath (Join-Path $tmpRoot "_rels\.rels") -Value $rels -Encoding UTF8
Set-Content -LiteralPath (Join-Path $tmpRoot "word\document.xml") -Value $document -Encoding UTF8

if (Test-Path $outPath) {
    Remove-Item -LiteralPath $outPath -Force
}

$zipPath = [System.IO.Path]::ChangeExtension($outPath, ".zip")
if (Test-Path $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}

Compress-Archive -Path (Join-Path $tmpRoot "*") -DestinationPath $zipPath -Force
Move-Item -LiteralPath $zipPath -Destination $outPath -Force
Remove-Item -LiteralPath $tmpRoot -Recurse -Force

Get-Item $outPath | Select-Object FullName, Length, LastWriteTime
