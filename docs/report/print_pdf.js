// Prints an HTML file to an A4 PDF with Chromium (Playwright).
// usage: node print_pdf.js page.html out.pdf [footer.html]   or   node print_pdf.js --png page.html out.png
const { chromium } = require('playwright');
const fs = require('fs');
const args = process.argv.slice(2);
(async () => {
  const b = await chromium.launch();
  if (args[0] === '--png') {
    const p = await b.newPage({ deviceScaleFactor: 3 });
    await p.goto('file://' + args[1], { waitUntil: 'load' });
    await p.locator('#shot').screenshot({ path: args[2] });
  } else {
    const p = await b.newPage();
    await p.goto('file://' + args[0], { waitUntil: 'load' });
    const footer = args[2] ? fs.readFileSync(args[2], 'utf8') : '';
    await p.pdf({ path: args[1], format: 'A4', printBackground: true,
                  displayHeaderFooter: !!footer, headerTemplate: '<div></div>',
                  footerTemplate: footer || '<div></div>',
                  margin: { top: '20mm', bottom: '20mm', left: '25mm', right: '20mm' } });
  }
  await b.close();
})();
