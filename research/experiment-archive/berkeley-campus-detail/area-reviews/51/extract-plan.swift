import Foundation
import PDFKit
let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
for i in 0..<doc.pageCount {
    if let page = doc.page(at: i), let txt = page.string, txt.lowercased().contains("zellerbach") {
        print(i+1, txt)
    }
}
