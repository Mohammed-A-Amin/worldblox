import Foundation
import PDFKit
import AppKit
let dir = CommandLine.arguments[1]
let url = URL(fileURLWithPath: dir + "/landscape-heritage.pdf")
let pdf = PDFDocument(url: url)!
for p in 50..<min(100,pdf.pageCount) {
    guard let pg = pdf.page(at:p) else { continue }
    let page = pg.string ?? ""
    if page.localizedCaseInsensitiveContains("Ludwig") || page.localizedCaseInsensitiveContains("Section B-B") || (62...69).contains(p) {
        print(p+1, page.prefix(260).replacingOccurrences(of:"\n",with:" "))
        let image = pg.thumbnail(of:NSSize(width:1800,height:1800),for:.cropBox)
        let rep = NSBitmapImageRep(data:image.tiffRepresentation!)!
        let output = URL(fileURLWithPath:dir + "/plan-page-" + String(p+1) + ".jpg")
        try rep.representation(using:.jpeg,properties:[:])!.write(to:output)
    }
}
