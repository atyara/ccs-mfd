# latexmk with pdfLaTeX and Biber, for TeX Live and MiKTeX
$pdf_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error %O %S';
@default_files = ('main.tex');
$bibtex_use = 2;
$clean_ext = 'bbl run.xml synctex.gz';
