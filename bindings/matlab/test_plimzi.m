function test_plimzi()
    rgb = zeros(2, 3, 3, 'uint8');
    for i = 1:3
        rgb(1, i, i) = 255;
    end
    gray = plimzi_filter(rgb);
    assert(isequal(gray, uint8([76 150 29; 0 0 0])));
    assert(isequal(plimzi_filter(gray), uint8([67 57 46; 34 28 23])));
    for bad = {single(rgb), zeros(1,2,4,'uint8'), zeros(0,2,'uint8')}
        try
            result = plimzi_filter(bad{1});
            error('Expected rejection');
        catch err
            assert(strcmp(err.identifier, 'plimzi:layout'));
        end
    end
end
